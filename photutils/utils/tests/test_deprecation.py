# Licensed under a 3-clause BSD style license - see LICENSE.rst
"""
Tests for the _deprecation module.
"""

import pickle  # nosec B403
import warnings
from copy import deepcopy
from types import FunctionType

import astropy.units as u
import numpy as np
import pytest
from astropy.table import QTable, Table, TableMergeError, join, unique
from numpy.testing import assert_allclose, assert_array_equal

import photutils
from photutils._future_column_names import (_future_column_names_var,
                                            use_future_column_names)
from photutils.utils._deprecation import (DeprecatedColumnQTable,
                                          DeprecatedColumnTable,
                                          DeprecatedDimensionlessArray,
                                          create_deprecated_table_from_data,
                                          create_empty_deprecated_qtable,
                                          deprecated, deprecated_attribute,
                                          deprecated_getattr,
                                          deprecated_positional_kwargs,
                                          deprecated_renamed_argument)
from photutils.utils.exceptions import PhotutilsDeprecationWarning

DEPRECATION_MAP = {'old': 'new', 'old_b': 'new_b'}


@pytest.fixture
def raw_data():
    """
    Provide a raw data dictionary for table creation.
    """
    return {'old': [3, 2, 1], 'old_b': [4, 5, 6], 'stable': [7, 8, 9]}


@pytest.fixture
def global_future_column_names():
    """
    Set the global ``photutils.future_column_names`` flag to `True`
    for the duration of a test.

    The flag is set and restored once, during setup and teardown on
    the main thread, so the test is safe to run with
    pytest-run-parallel.
    """
    original = photutils.future_column_names
    photutils.future_column_names = True
    yield
    photutils.future_column_names = original


class TestDeprecatedColumn:
    """
    Tests for DeprecatedColumnTable and DeprecatedColumnQTable.
    """

    def test_creation_and_type(self, raw_data):
        """
        Test that the factory creates the correct object type.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        assert isinstance(table, DeprecatedColumnTable)
        assert not isinstance(table, DeprecatedColumnQTable)
        assert set(table.colnames) == {'new', 'new_b', 'stable'}

        qtable = create_deprecated_table_from_data(
            raw_data, DEPRECATION_MAP, use_qtable=True)
        assert isinstance(qtable, DeprecatedColumnQTable)

    def test_masked_creation(self, raw_data):
        """
        Test that kwargs like "masked" are passed through correctly.
        """
        table = create_deprecated_table_from_data(
            raw_data, DEPRECATION_MAP, masked=True,
        )
        assert isinstance(table, DeprecatedColumnTable)
        assert table.masked is True
        table['new'].mask[0] = True
        assert np.all(table['new'].mask == [True, False, False])

    def test_getitem_access(self, raw_data):
        """
        Test deprecated access via __getitem__.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)

        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            col = table['old']
        assert np.all(col == table['new'])

        match = "'old_b' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            sub_table = table[['stable', 'old_b']]
        assert sub_table.colnames == ['stable', 'new_b']

    def test_setitem_assignment(self, raw_data):
        """
        Test deprecated assignment via __setitem__.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            table['old'] = [100, 200, 300]
        assert np.all(table['new'] == [100, 200, 300])

    def test_delitem_and_remove(self, raw_data):
        """
        Test deprecated deletion via __delitem__ and remove methods.
        """
        table1 = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            del table1['old']
        assert 'new' not in table1.colnames

        table2 = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            table2.remove_column('old')
        assert 'new' not in table2.colnames

    def test_keep_columns(self, raw_data):
        """
        Test deprecated use in keep_columns.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            table.keep_columns(['stable', 'old'])
        assert set(table.colnames) == {'stable', 'new'}

    def test_rename_methods(self, raw_data):
        """
        Test deprecated use in rename_column and rename_columns.
        """
        table1 = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            table1.rename_column('old', 'final_name_1')
        assert 'final_name_1' in table1.colnames
        assert 'new' not in table1.colnames

        table2 = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        with pytest.warns(PhotutilsDeprecationWarning):
            table2.rename_columns(['old', 'old_b'], ['final1', 'final2'])
        assert set(table2.colnames) == {'final1', 'final2', 'stable'}

    def test_data_operations(self, raw_data):
        """
        Test deprecated use in sort, group_by, and unique.
        """
        table_sort = create_deprecated_table_from_data(raw_data,
                                                       DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            table_sort.sort('old')
        assert table_sort['new'][0] == 1

        table_group = create_deprecated_table_from_data(raw_data,
                                                        DEPRECATION_MAP)
        match = "'old_b' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            groups = table_group.group_by('old_b')
        assert len(groups.groups) == 3

        table_unique = create_deprecated_table_from_data(raw_data,
                                                         DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            unique_table = unique(table_unique, keys='old')
        assert len(unique_table) == 3

    def test_join(self, raw_data, recwarn):
        """
        Test deprecated use in the standalone join function.
        """
        table1 = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        table2 = Table({'new': [1, 3], 'extra': [1.1, 3.3]})

        match = "Left table does not have key column 'old'"
        with pytest.raises(TableMergeError, match=match):
            join(table1, table2, keys='old')

        # Test that it works correctly with the new name and issues no
        # warnings
        joined = join(table1, table2, keys='new')
        assert 'extra' in joined.colnames
        assert len(joined) == 2
        assert len(recwarn) == 0

    def test_indexing(self, raw_data, recwarn):
        """
        Test deprecated use in add_index and remove_indices.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            table.add_index('old')

        assert len(table.indices) == 1
        assert table.indices[0].columns[0].name == 'new'

        # The `pytest.warns` context manager consumes the warning. Now we can
        # test that the next operation issues no new warnings.
        table.remove_indices('new')
        assert not table.indices
        assert len(recwarn) == 0

    def test_non_string_access_no_warning(self, raw_data, recwarn):
        """
        Test that nonstring access does not trigger warnings.

        This ensures that row access via integers or slices does not
        incorrectly engage the name translation logic.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)

        # Access a row by integer
        row = table[0]
        assert row['new'] == 3

        # Slice rows
        sliced = table[0:2]
        assert len(sliced) == 2

        # Assign and delete a row by integer
        table[0] = (30, 40, 70)
        assert table['new'][0] == 30
        del table[1]
        assert len(table) == 2
        assert list(table['new']) == [30, 1]

        # Assert that no warnings were recorded during these operations
        assert len(recwarn) == 0

    def test_contains(self, raw_data):
        """
        Test deprecated use in ``in`` checks.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            assert 'old' in table

        # Nondeprecated column: no warning
        assert 'stable' in table

        # Missing column: no warning
        assert 'missing' not in table

    def test_deepcopy_preserves_deprecation(self, raw_data):
        """
        Test that deepcopy() preserves deprecation behavior and copies
        the data and metadata.
        """
        table = create_deprecated_table_from_data(
            raw_data, DEPRECATION_MAP, since='3.0', until='4.0')
        table.meta['key'] = [1, 2]
        copied = deepcopy(table)

        assert isinstance(copied, DeprecatedColumnTable)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
            col = copied['old']
        assert np.all(col == [3, 2, 1])
        msg = str(record[0].message)
        assert 'in version 3.0' in msg
        assert 'version 4.0' in msg

        # Ensure the column data are deep-copied
        table['new'][0] = 999
        assert copied['new'][0] == 3

        # Ensure the metadata are deep-copied
        table.meta['key'].append(3)
        assert copied.meta['key'] == [1, 2]

    def test_copy_preserves_deprecation(self, raw_data):
        """
        Test that copy() preserves deprecation behavior.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        copied = table.copy()

        assert isinstance(copied, DeprecatedColumnTable)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            col = copied['old']
        assert np.all(col == [3, 2, 1])

        # Ensure it's a true copy. Modifying original doesn't affect copy
        table['new'][0] = 999
        assert copied['new'][0] == 3

    def test_remove_columns(self, raw_data):
        """
        Test deprecated use in remove_columns (plural).
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        with pytest.warns(PhotutilsDeprecationWarning):
            table.remove_columns(['old', 'old_b'])
        assert table.colnames == ['stable']

    def test_replace_column(self, raw_data):
        """
        Test deprecated use in replace_column.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            table.replace_column('old', [100, 200, 300])
        assert np.all(table['new'] == [100, 200, 300])

    def test_empty_deprecation_map(self, raw_data, recwarn):
        """
        Test a table with an empty deprecation map (no deprecated names).
        """
        table = create_deprecated_table_from_data(raw_data, {})  # empty map
        # All operations should work without any warnings
        assert set(table.colnames) == {'old', 'old_b', 'stable'}
        col = table['old']
        assert np.all(col == [3, 2, 1])
        table.sort('old')
        assert 'old' in table
        assert len(recwarn) == 0

    def test_add_index_list(self, raw_data):
        """
        Test deprecated use in add_index with a list of column names.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        with pytest.warns(PhotutilsDeprecationWarning):
            table.add_index(['old', 'old_b'])
        assert len(table.indices) == 1
        index_col_names = [c.name for c in table.indices[0].columns]
        assert index_col_names == ['new', 'new_b']

    def test_remove_indices_deprecated(self, raw_data):
        """
        Test deprecated use in remove_indices.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        table.add_index('new')
        assert len(table.indices) == 1
        with pytest.warns(PhotutilsDeprecationWarning):
            table.remove_indices('old')
        assert len(table.indices) == 0

    def test_copy_with_none_deprecation_map(self):
        """
        Test that copy() works when deprecation_map is None.
        """
        table = DeprecatedColumnTable({'a': [1, 2, 3]})
        table.deprecation_map = None
        copied = table.copy()
        assert copied.deprecation_map is None
        assert np.all(copied['a'] == [1, 2, 3])

    def test_create_empty_deprecated_qtable(self):
        """
        Test creating an empty QTable and adding columns incrementally.
        """
        table = create_empty_deprecated_qtable(DEPRECATION_MAP)
        assert isinstance(table, DeprecatedColumnQTable)
        assert len(table) == 0

        # Add columns using new names
        table['new'] = [1, 2, 3]
        table['stable'] = [4, 5, 6]

        # Access via deprecated name
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            col = table['old']
        assert np.all(col == [1, 2, 3])

    def test_since_per_column(self):
        """
        Test the message when "since" maps each column name to its
        version.
        """
        since = {'old': '3.0', 'old_b': '3.2'}
        table = create_empty_deprecated_qtable(DEPRECATION_MAP,
                                               since=since)
        table['new'] = [1, 2, 3]
        table['new_b'] = [4, 5, 6]
        match = "'old' was deprecated in version 3.0"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            _ = table['old']
        match = "'old_b' was deprecated in version 3.2"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            _ = table['old_b']

    def test_slice_preserves_deprecation(self, raw_data):
        """
        Test that slicing preserves deprecation behavior.
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)
        sliced = table[0:2]

        assert isinstance(sliced, DeprecatedColumnTable)
        match = "'old' was deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            col = sliced['old']
        assert np.all(col == [3, 2])

    def test_translate_names_non_string(self, raw_data, recwarn):
        """
        Test that _translate_names passes through nonstring/nonsequence
        values unchanged (e.g., a Table used as group_by keys).
        """
        table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP)

        # group_by accepts a Table as keys. _translate_names should pass
        # it through without modification or warnings
        key_table = Table({'new': [3, 2, 1]})
        groups = table.group_by(key_table)
        assert len(groups.groups) == 3
        assert len(recwarn) == 0


# Each operation uses a deprecated column name once, through one public
# entry point, so the warning must point at the lambda line here.
COLUMN_OPERATIONS = {
    'getitem': lambda tbl: tbl['old'],
    'getitem_list': lambda tbl: tbl[['old', 'stable']],
    'getitem_tuple': lambda tbl: tbl[('old', 'stable')],
    'setitem': lambda tbl: tbl.__setitem__('old', [0, 0, 0]),
    'delitem': lambda tbl: tbl.__delitem__('old'),
    'contains': lambda tbl: 'old' in tbl,
    'keep_columns': lambda tbl: tbl.keep_columns('old'),
    'keep_columns_list': lambda tbl: tbl.keep_columns(['old', 'stable']),
    'remove_column': lambda tbl: tbl.remove_column('old'),
    'remove_columns': lambda tbl: tbl.remove_columns('old'),
    'remove_columns_list': lambda tbl: tbl.remove_columns(['old',
                                                           'stable']),
    'rename_column': lambda tbl: tbl.rename_column('old', 'other'),
    'rename_columns': lambda tbl: tbl.rename_columns(['old'], ['other']),
    'replace_column': lambda tbl: tbl.replace_column('old', [0, 0, 0]),
    'add_index': lambda tbl: tbl.add_index('old'),
    'add_index_list': lambda tbl: tbl.add_index(['old', 'stable']),
    'remove_indices': lambda tbl: tbl.remove_indices('old'),
    'sort': lambda tbl: tbl.sort('old'),
    'sort_list': lambda tbl: tbl.sort(['old', 'stable']),
    'group_by': lambda tbl: tbl.group_by('old'),
    'group_by_list': lambda tbl: tbl.group_by(['old', 'stable']),
}


@pytest.mark.parametrize('use_qtable', [False, True])
@pytest.mark.parametrize('operation', list(COLUMN_OPERATIONS))
def test_deprecated_column_warning_points_at_caller(raw_data, use_qtable,
                                                    operation):
    """
    Test that each public entry point of the deprecated-column tables
    attributes its single warning to the caller line.
    """
    table = create_deprecated_table_from_data(raw_data, DEPRECATION_MAP,
                                              use_qtable=use_qtable)
    if operation == 'remove_indices':
        table.add_index('new')
    match = "The column name 'old' was deprecated"
    with pytest.warns(PhotutilsDeprecationWarning, match=match) as record:
        COLUMN_OPERATIONS[operation](table)
    assert len(record) == 1
    assert record[0].filename == __file__


class TestFutureColumnNames:
    """
    Tests for the ``photutils.future_column_names`` opt-in flag.
    """

    def setup_method(self):
        self._original = photutils.future_column_names
        photutils.future_column_names = True

    def teardown_method(self):
        photutils.future_column_names = self._original

    def test_from_data_returns_plain_table(self, raw_data):
        """
        Test that create_deprecated_table_from_data returns a plain
        Table when the flag is set.
        """
        table = create_deprecated_table_from_data(
            raw_data, DEPRECATION_MAP)
        assert type(table) is Table
        assert set(table.colnames) == {'new', 'new_b', 'stable'}

    def test_from_data_returns_plain_qtable(self, raw_data):
        """
        Test that create_deprecated_table_from_data returns a plain
        QTable when the flag is set and use_qtable=True.
        """
        table = create_deprecated_table_from_data(
            raw_data, DEPRECATION_MAP, use_qtable=True)
        assert type(table) is QTable

    def test_from_data_no_warnings(self, raw_data, recwarn):
        """
        Test that accessing columns on a plain table created with the
        flag does not issue deprecation warnings.
        """
        table = create_deprecated_table_from_data(
            raw_data, DEPRECATION_MAP)
        _ = table['new']
        assert len(recwarn) == 0

    def test_from_data_old_name_raises(self, raw_data):
        """
        Test that accessing a deprecated name on a plain table created
        with the flag raises KeyError.
        """
        table = create_deprecated_table_from_data(
            raw_data, DEPRECATION_MAP)
        with pytest.raises(KeyError):
            table['old']

    def test_empty_returns_plain_qtable(self):
        """
        Test that create_empty_deprecated_qtable returns a plain QTable
        when the flag is set.
        """
        table = create_empty_deprecated_qtable(DEPRECATION_MAP)
        assert type(table) is QTable
        assert len(table) == 0


class TestUseFutureColumnNames:
    """
    Tests for the ``use_future_column_names`` context manager.
    """

    def test_context_manager_returns_plain_table(self, raw_data):
        """
        Test that the context manager makes
        create_deprecated_table_from_data return a plain Table.
        """
        with use_future_column_names():
            table = create_deprecated_table_from_data(
                raw_data, DEPRECATION_MAP)
        assert type(table) is Table
        assert set(table.colnames) == {'new', 'new_b', 'stable'}

    def test_context_manager_returns_plain_qtable(self, raw_data):
        """
        Test that the context manager makes
        create_deprecated_table_from_data return a plain QTable.
        """
        with use_future_column_names():
            table = create_deprecated_table_from_data(
                raw_data, DEPRECATION_MAP, use_qtable=True)
        assert type(table) is QTable

    def test_context_manager_empty_qtable(self):
        """
        Test that the context manager makes
        create_empty_deprecated_qtable return a plain QTable.
        """
        with use_future_column_names():
            table = create_empty_deprecated_qtable(DEPRECATION_MAP)
        assert type(table) is QTable
        assert len(table) == 0

    def test_global_unchanged_after_context(self):
        """
        Test that the global flag is unchanged after the context
        manager exits.
        """
        original = photutils.future_column_names
        with use_future_column_names():
            pass
        assert photutils.future_column_names == original

    def test_outside_context_uses_global(self, raw_data):
        """
        Test that outside the context manager, the global flag is
        respected and deprecated table behavior is used.
        """
        assert not photutils.future_column_names
        with use_future_column_names():
            pass
        # Outside the context, should use the deprecated table
        table = create_deprecated_table_from_data(
            raw_data, DEPRECATION_MAP)
        assert type(table) is DeprecatedColumnTable

    def test_nested_context_managers(self, raw_data):
        """
        Test that nested context managers work correctly with different
        values.
        """
        with use_future_column_names(enabled=True):
            table1 = create_deprecated_table_from_data(
                raw_data, DEPRECATION_MAP)
            assert type(table1) is Table

            with use_future_column_names(enabled=False):
                table2 = create_deprecated_table_from_data(
                    raw_data, DEPRECATION_MAP)
                assert type(table2) is DeprecatedColumnTable

            # Back to the outer context
            table3 = create_deprecated_table_from_data(
                raw_data, DEPRECATION_MAP)
            assert type(table3) is Table

    @pytest.mark.usefixtures('global_future_column_names')
    def test_context_manager_disabled(self, raw_data):
        """
        Test that use_future_column_names(enabled=False) forces the
        deprecated table behavior even if the global flag is True.
        """
        with use_future_column_names(enabled=False):
            table = create_deprecated_table_from_data(
                raw_data, DEPRECATION_MAP)
            assert type(table) is DeprecatedColumnTable

    def test_restores_on_exception(self):
        """
        Test that the context manager restores state even if an
        exception occurs.
        """
        sentinel_before = _future_column_names_var.get()
        msg = 'test error'
        with use_future_column_names(), pytest.raises(ValueError, match=msg):
            raise ValueError(msg)
        assert _future_column_names_var.get() == sentinel_before


@deprecated_positional_kwargs('1.0', until='2.0')
def _example_func(a, b=10, c=20):
    """
    Example function for testing deprecated_positional_kwargs.
    """
    return a + b + c


class TestDeprecatedPositionalKwargs:
    """
    Tests for the deprecated_positional_kwargs decorator.
    """

    def test_no_warning_at_limit(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = _example_func(1)
        assert result == 31

    def test_no_warning_keyword_only(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = _example_func(1, b=5, c=3)
        assert result == 9

    def test_warns_when_exceeded(self):
        match = "'_example_func'"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            result = _example_func(1, 2)
        assert result == 23

    def test_warning_message_versions(self):
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _example_func(1, 2, 3)
        msg = str(record[0].message)
        assert '1.0' in msg
        assert '2.0' in msg

    def test_warning_names_single(self):
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _example_func(1, 2)
        msg = str(record[0].message)
        assert "Passing 'b' positionally" in msg
        assert "'c'" not in msg
        assert 'Pass it as a keyword argument' in msg
        assert 'b=...' in msg

    def test_warning_names_two(self):
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _example_func(1, 2, 3)
        msg = str(record[0].message)
        assert "'b' and 'c'" in msg
        assert 'Pass them as keyword arguments' in msg
        assert 'b=..., c=...' in msg

    def test_warning_names_three(self):
        @deprecated_positional_kwargs('1.0')
        def _func(a, b=1, c=2, d=3):
            return a + b + c + d

        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _func(1, 2, 3, 4)
        msg = str(record[0].message)
        assert "'b', 'c', and 'd'" in msg
        assert 'Pass them as keyword arguments' in msg
        assert 'b=..., c=..., d=...' in msg

    def test_return_value_preserved(self):
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            assert _example_func(5, 3, 2) == 10
        assert _example_func(5) == 35

    def test_preserves_metadata(self):
        assert _example_func.__name__ == '_example_func'
        assert 'Example function' in _example_func.__doc__

    def test_zero_positional(self):
        @deprecated_positional_kwargs('1.5', until='2.5')
        def _no_pos(x=0):
            return x

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = _no_pos(x=42)
        assert result == 42

        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = _no_pos(42)
        assert result == 42
        msg = str(record[0].message)
        assert "'x'" in msg
        assert 'Pass it as a keyword argument' in msg
        assert 'x=...' in msg

    def test_no_until(self):
        @deprecated_positional_kwargs('3.0')
        def _func(a, b=10):
            return a + b

        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = _func(1, 2)
        assert result == 3
        msg = str(record[0].message)
        assert '3.0' in msg
        assert 'a future version' in msg
        assert "'b'" in msg
        assert 'b=...' in msg

    def test_until_keyword_only(self):
        match = 'takes 1 positional argument'
        with pytest.raises(TypeError, match=match):
            # until passed positionally
            deprecated_positional_kwargs('1.0', '2.0')

    def test_since_until_int(self):
        @deprecated_positional_kwargs(3, until=4)
        def _func(a, b=10):
            return a + b

        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = _func(1, 2)
        assert result == 3
        msg = str(record[0].message)
        assert '3' in msg
        assert '4' in msg

    def test_multiple_required_args(self):
        @deprecated_positional_kwargs('1.0')
        def _func(a, b, c=10):
            return a + b + c

        # Two required positional args should not warn
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = _func(1, 2)
        assert result == 13

        # Third (optional) arg passed positionally should warn
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = _func(1, 2, 3)
        assert result == 6
        msg = str(record[0].message)
        assert "'c'" in msg
        assert "Passing 'c'" in msg
        assert "'a'" not in msg
        assert "'b'" not in msg

    def test_positional_only_params(self):
        @deprecated_positional_kwargs('1.0')
        def _func(a, /, b=10):
            return a + b

        # Positional-only arg should not warn
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = _func(1)
        assert result == 11

        # Optional arg passed positionally should warn
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = _func(1, 2)
        assert result == 3
        msg = str(record[0].message)
        assert "'b'" in msg

    def test_keyword_only_params_not_named(self):
        @deprecated_positional_kwargs('1.0')
        def _func(a, b=10, *, c=20):
            return a + b + c

        # The extra positional argument cannot be bound to the
        # keyword-only parameter, so the call fails and the warning
        # names only the optional positional parameter
        with (pytest.warns(PhotutilsDeprecationWarning) as record,
              pytest.raises(TypeError, match='positional argument')):
            _func(1, 2, 3)
        assert len(record) == 1
        msg = str(record[0].message)
        assert "Passing 'b' positionally" in msg
        assert "'c'" not in msg

    def test_no_warning_without_optional_positional(self):
        @deprecated_positional_kwargs('1.0')
        def _func(a, *, b=10):
            return a + b

        # No parameter can be passed positionally by mistake, so only
        # the TypeError of the call is raised
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            with pytest.raises(TypeError, match='positional argument'):
                _func(1, 2)

    def test_var_positional_params_not_named(self):
        @deprecated_positional_kwargs('1.0')
        def _func(a, b=10, *args):
            return a + b + sum(args)

        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = _func(1, 2, 3, 4)
        assert result == 10
        assert len(record) == 1
        msg = str(record[0].message)
        assert "Passing 'b' positionally" in msg
        assert "'args'" not in msg


@deprecated_renamed_argument('b', 'new', '1.0', until='2.0')
def _example_func2(a, new, *, c=20):
    """
    Example function for testing deprecated_renamed_argument.
    """
    return a + new + c


@deprecated_renamed_argument('b', 'new', '1.0', until=None)
def _example_func3(a, new, *, c=20):
    """
    Example function for testing deprecated_renamed_argument
    with no "until" version specified.
    """
    return a + new + c


def test_deprecated_renamed_argument():
    # Test that using the new name works without warnings
    result = _example_func2(1, new=5, c=3)
    assert result == 9

    # Test that using the old name issues a warning and still works
    with pytest.warns(PhotutilsDeprecationWarning) as record:
        result = _example_func2(1, b=5, c=3)
    assert result == 9
    msg = str(record[0].message)
    assert "'b' was deprecated" in msg
    assert "'new'" in msg
    assert 'version 2.0' in msg

    # Test that if until=None, the warning is issued but no end version
    # is mentioned
    with pytest.warns(PhotutilsDeprecationWarning) as record:
        result = _example_func3(1, b=5, c=3)
    assert result == 9
    msg = str(record[0].message)
    assert 'deprecated' in msg.lower()
    assert 'future version' in msg


def test_deprecated_renamed_argument_always_warns():
    # Test that the warning is issued on every call, not just the first
    # time from a given call site.
    with pytest.warns(PhotutilsDeprecationWarning):
        _example_func2(1, b=5)
    with pytest.warns(PhotutilsDeprecationWarning):
        _example_func2(1, b=5)


@deprecated_renamed_argument(['b', 'd', 'e'], ['new', 'new_d', None],
                             ['1.0', '1.5', '1.5'], until='2.0')
@deprecated_positional_kwargs('1.0', until='2.0', stacklevel=3)
def _example_func_list(a, new, new_d=1, e=None, *, c=20):  # noqa: ARG001
    """
    Example function for testing a list of renamed arguments combined
    with the deprecated_positional_kwargs decorator.
    """
    return a + new + new_d + c


class TestDeprecatedRenamedArgumentList:
    """
    Tests for deprecated_renamed_argument with lists of names.
    """

    def test_new_names_no_warning(self):
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            result = _example_func_list(1, new=5, new_d=2, c=3)
        assert result == 11

    @pytest.mark.parametrize(('kwargs', 'old', 'since', 'advice'),
                             [({'b': 5}, 'b', '1.0',
                               " Use argument 'new' instead."),
                              ({'new': 5, 'd': 2}, 'd', '1.5',
                               " Use argument 'new_d' instead."),
                              ({'new': 5, 'e': 2}, 'e', '1.5', '')])
    def test_old_name_message(self, kwargs, old, since, advice):
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _example_func_list(1, **kwargs)
        expected = (f"'{old}' was deprecated in version {since} and will "
                    f'be removed in version 2.0.{advice}')
        assert str(record[0].message) == expected

    def test_old_name_value(self):
        with pytest.warns(PhotutilsDeprecationWarning):
            result = _example_func_list(1, b=5, d=2)
        assert result == 28

    def test_both_names_raises(self):
        match = 'cannot specify both "b" and "new"'
        with (pytest.warns(PhotutilsDeprecationWarning),
              pytest.raises(TypeError, match=match)):
            _example_func_list(1, b=5, new=5)

    def test_single_since(self):
        @deprecated_renamed_argument(['b', 'd'], ['new', 'new_d'], '1.0')
        def _func(new, *, new_d=1):
            return new + new_d

        with pytest.warns(PhotutilsDeprecationWarning,
                          match='version 1.0') as record:
            result = _func(b=1, d=2)
        assert result == 3
        assert len(record) == 2
        assert 'future version' in str(record[0].message)

    def test_warnings_point_at_caller(self):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter('always')
            _example_func_list(1, 2, 3, e=4)
        assert len(record) == 2
        assert 'positionally' in str(record[1].message)
        for item in record:
            assert item.filename == __file__


class TestDeprecatedRenamedArgumentAlternative:
    """
    Tests for the ``alternative`` of a removed argument, which has no
    new name.
    """

    def test_list(self):
        @deprecated_renamed_argument(['b', 'e'], ['new', None], '1.0',
                                     until='2.0',
                                     alternative=[None, 'other'])
        def _func(new, *, e=None, other=None):
            return new, e, other

        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = _func(b=1, e=2)
        assert result == (1, 2, None)
        assert len(record) == 2
        assert str(record[0].message) == (
            "'b' was deprecated in version 1.0 and will be removed in "
            "version 2.0. Use argument 'new' instead.")
        assert str(record[1].message) == (
            "'e' was deprecated in version 1.0 and will be removed in "
            "version 2.0. Use argument 'other' instead.")

    def test_single_no_until(self):
        @deprecated_renamed_argument('e', None, '1.0', alternative='other')
        def _func(*, e=None, other=None):
            return e, other

        with pytest.warns(PhotutilsDeprecationWarning) as record:
            result = _func(e=2)
        assert result == (2, None)
        assert str(record[0].message) == (
            "'e' was deprecated in version 1.0 and will be removed in "
            "a future version. Use argument 'other' instead.")

    @pytest.mark.parametrize('until', [None, '2.0'])
    def test_renamed_argument(self, until):
        match = "An alternative cannot be given for 'b'"
        with pytest.raises(ValueError, match=match):
            deprecated_renamed_argument('b', 'new', '1.0', until=until,
                                        alternative='other')
        with pytest.raises(ValueError, match=match):
            deprecated_renamed_argument(['b', 'e'], ['new', None], '1.0',
                                        until=until,
                                        alternative=['other', None])


def test_deprecated_positional_kwargs_stacklevel():
    def _wrapper(func):
        def wrapper(*args, **kwargs):
            return func(*args, **kwargs)
        return wrapper

    @_wrapper
    @deprecated_positional_kwargs('1.0', stacklevel=3)
    def _func(a, b=10):
        return a + b

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter('always')
        result = _func(1, 2)
    assert result == 3
    assert len(record) == 1
    assert record[0].filename == __file__


class TestColumnDeprecationUntil:
    """
    Tests for the ``until`` parameter in column deprecation.
    """

    def test_until_in_warning_message(self):
        """
        Test that the removal version appears in the warning message.
        """
        table = create_deprecated_table_from_data(
            {'old': [1]}, DEPRECATION_MAP, until='5.0')
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = table['old']
        msg = str(record[0].message)
        assert 'version 5.0' in msg

    def test_until_none(self):
        """
        Test that without ``until``, the message says "a future
        version".
        """
        table = create_deprecated_table_from_data(
            {'old': [1]}, DEPRECATION_MAP)
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = table['old']
        msg = str(record[0].message)
        assert 'a future version' in msg

    def test_future_column_names(self):
        """
        Test that the warning mentions ``future_column_names``.
        """
        table = create_deprecated_table_from_data(
            {'old': [1]}, DEPRECATION_MAP)
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = table['old']
        msg = str(record[0].message)
        assert 'future_column_names' in msg

    def test_until_preserved_on_copy(self):
        """
        Test that copy() preserves the ``until`` value.
        """
        table = create_deprecated_table_from_data(
            {'old': [1]}, DEPRECATION_MAP, until='5.0')
        copied = table.copy()
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = copied['old']
        msg = str(record[0].message)
        assert 'version 5.0' in msg

    def test_until_preserved_on_slice(self):
        """
        Test that slicing preserves the ``until`` value.
        """
        table = create_deprecated_table_from_data(
            {'old': [1, 2]}, DEPRECATION_MAP, until='5.0')
        sliced = table[0:1]
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = sliced['old']
        msg = str(record[0].message)
        assert 'version 5.0' in msg

    def test_empty_qtable_until(self):
        """
        Test that create_empty_deprecated_qtable passes ``until``.
        """
        table = create_empty_deprecated_qtable(
            DEPRECATION_MAP, until='6.0')
        table['new'] = [1, 2]
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = table['old']
        msg = str(record[0].message)
        assert 'version 6.0' in msg

    def test_since_in_warning_message(self):
        """
        Test that the deprecation version appears in the warning
        message.
        """
        table = create_deprecated_table_from_data(
            {'old': [1]}, DEPRECATION_MAP, since='3.0')
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = table['old']
        msg = str(record[0].message)
        assert 'in version 3.0' in msg

    def test_since_none(self):
        """
        Test that without ``since``, the message does not mention a
        deprecation version.
        """
        table = create_deprecated_table_from_data(
            {'old': [1]}, DEPRECATION_MAP)
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = table['old']
        msg = str(record[0].message)
        assert 'was deprecated.' in msg
        assert 'was deprecated in version' not in msg

    def test_since_and_until(self):
        """
        Test that both ``since`` and ``until`` appear in the warning.
        """
        table = create_deprecated_table_from_data(
            {'old': [1]}, DEPRECATION_MAP, since='3.0', until='4.0')
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = table['old']
        msg = str(record[0].message)
        assert 'in version 3.0' in msg
        assert 'version 4.0' in msg

    def test_since_preserved_on_copy(self):
        """
        Test that copy() preserves the ``since`` value.
        """
        table = create_deprecated_table_from_data(
            {'old': [1]}, DEPRECATION_MAP, since='3.0', until='4.0')
        copied = table.copy()
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = copied['old']
        msg = str(record[0].message)
        assert 'in version 3.0' in msg
        assert 'version 4.0' in msg

    def test_since_preserved_on_slice(self):
        """
        Test that slicing preserves the ``since`` value.
        """
        table = create_deprecated_table_from_data(
            {'old': [1, 2]}, DEPRECATION_MAP, since='3.0', until='4.0')
        sliced = table[0:1]
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = sliced['old']
        msg = str(record[0].message)
        assert 'in version 3.0' in msg

    def test_empty_qtable_since(self):
        """
        Test that create_empty_deprecated_qtable passes ``since``.
        """
        table = create_empty_deprecated_qtable(
            DEPRECATION_MAP, since='3.0', until='4.0')
        table['new'] = [1, 2]
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = table['old']
        msg = str(record[0].message)
        assert 'in version 3.0' in msg
        assert 'version 4.0' in msg


class _ExampleObj:
    """
    A helper class for testing ``deprecated_getattr``.
    """

    def __init__(self):
        self.new_attr = 42
        self._deprecated_attrs = {'old_attr': 'new_attr'}

    def __getattr__(self, name):
        return deprecated_getattr(self, name, self._deprecated_attrs)


class _ExampleObjSinceUntil:
    """
    A helper class for testing ``deprecated_getattr`` with since/until.
    """

    def __init__(self):
        self.new_attr = 42
        self._deprecated_attrs = {'old_attr': 'new_attr'}

    def __getattr__(self, name):
        return deprecated_getattr(self, name, self._deprecated_attrs,
                                  since='3.0', until='4.0')


class TestDeprecatedGetattr:
    """
    Tests for the ``deprecated_getattr`` helper function.
    """

    def test_deprecated_access_warns(self):
        """
        Test that accessing a deprecated attribute issues a warning.
        """
        obj = _ExampleObj()
        match = "'old_attr'.*deprecated"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            val = obj.old_attr
        assert val == 42

    def test_new_name_no_warning(self):
        """
        Test that the new attribute does not trigger a warning.
        """
        obj = _ExampleObj()
        assert obj.new_attr == 42

    def test_unknown_attr_raises(self):
        """
        Test that an unknown attribute raises AttributeError.
        """
        obj = _ExampleObj()
        match = 'no attribute'
        with pytest.raises(AttributeError, match=match):
            _ = obj.nonexistent

    def test_message_no_since_no_until(self):
        """
        Test the default message (no "since", no "until").
        """
        obj = _ExampleObj()
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = obj.old_attr
        msg = str(record[0].message)
        assert "'old_attr'" in msg
        assert "'new_attr'" in msg
        assert 'a future version' in msg
        assert 'in version' not in msg

    def test_message_with_since_and_until(self):
        """
        Test the message includes "since" and "until" versions.
        """
        obj = _ExampleObjSinceUntil()
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            _ = obj.old_attr
        msg = str(record[0].message)
        assert 'in version 3.0' in msg
        assert 'version 4.0' in msg

    def test_message_with_since_only(self):
        """
        Test the message when only "since" is provided.
        """
        obj = _ExampleObj()
        dep_map = {'x': 'y'}
        obj.y = 99
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            val = deprecated_getattr(obj, 'x', dep_map, since='2.0')
        assert val == 99
        msg = str(record[0].message)
        assert 'in version 2.0' in msg
        assert 'a future version' in msg

    def test_message_with_until_only(self):
        """
        Test the message when only "until" is provided.
        """
        obj = _ExampleObj()
        dep_map = {'x': 'y'}
        obj.y = 99
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            val = deprecated_getattr(obj, 'x', dep_map, until='5.0')
        assert val == 99
        msg = str(record[0].message)
        assert 'version 5.0' in msg
        # since was not given, so "deprecated in version" should not appear
        assert 'deprecated in version' not in msg

    def test_message_with_since_per_name(self):
        """
        Test the message when "since" maps each name to its version.
        """
        obj = _ExampleObj()
        dep_map = {'x': 'y', 'z': 'y'}
        obj.y = 99
        since = {'x': '2.0', 'z': '2.1'}
        match = "'x' attribute was deprecated in version 2.0"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            deprecated_getattr(obj, 'x', dep_map, since=since)
        match = "'z' attribute was deprecated in version 2.1"
        with pytest.warns(PhotutilsDeprecationWarning, match=match):
            deprecated_getattr(obj, 'z', dep_map, since=since)


@deprecated('1.0', until='2.0')
def _example_func4(a, b=10, c=20):
    """
    Example function for testing deprecated_positional_kwargs.
    """
    return a + b + c


@deprecated('1.0')
def _example_func5(a, b=10, c=20):
    """
    Example function for testing deprecated_positional_kwargs.
    """
    return a + b + c


def test_deprecated():
    """
    Test the basic functionality of the @deprecated decorator.
    """
    with pytest.warns(PhotutilsDeprecationWarning) as record:
        result = _example_func4(1, 2, 3)
    assert result == 6
    msg = str(record[0].message)
    assert 'version 1.0' in msg
    assert 'version 2.0' in msg

    with pytest.warns(PhotutilsDeprecationWarning) as record:
        result = _example_func5(1, 2, 3)
    assert result == 6
    msg = str(record[0].message)
    assert 'version 1.0' in msg
    assert 'a future version' in msg


class TestDeprecatedNames:
    """
    Test that the warning of the @deprecated decorator names the
    deprecated function, method, or class.
    """

    @staticmethod
    def _check(func, message):
        with pytest.warns(PhotutilsDeprecationWarning) as record:
            func()
        assert len(record) == 1
        assert str(record[0].message) == message
        assert record[0].filename == __file__

    @pytest.mark.parametrize('alternative', [None, 'new_function'])
    def test_function(self, alternative):
        @deprecated('3.2', alternative=alternative, until='4.0')
        def old_function():
            """
            Old function.
            """
            return 1

        use = '' if alternative is None else ' Use new_function instead.'
        message = ("The 'old_function' function was deprecated in version "
                   f'3.2.{use} It will be removed in version 4.0.')
        self._check(old_function, message)

    @pytest.mark.parametrize('alternative', [None, 'Example.new_method'])
    def test_method(self, alternative):
        class Example:
            @deprecated('3.2', alternative=alternative, until='4.0')
            def old_method(self):
                """
                Old method.
                """
                return 1

        use = ('' if alternative is None
               else ' Use Example.new_method instead.')
        message = ("The 'Example.old_method' method was deprecated in "
                   f'version 3.2.{use} It will be removed in version 4.0.')
        self._check(Example().old_method, message)

    @pytest.mark.parametrize('alternative', [None, 'NewClass'])
    def test_class(self, alternative):
        @deprecated('3.2', alternative=alternative, until='4.0')
        class OldClass:
            """
            Old class.
            """

        use = '' if alternative is None else ' Use NewClass instead.'
        message = ("The 'OldClass' class was deprecated in version 3.2."
                   f'{use} It will be removed in version 4.0.')
        self._check(OldClass, message)

    def test_property(self):
        class Example:
            @property
            @deprecated('3.2', alternative="the 'new' attribute",
                        until='4.0', obj_type='attribute')
            def old(self):
                """
                Old attribute.
                """
                return 1

        message = ("The 'Example.old' attribute was deprecated in version "
                   "3.2. Use the 'new' attribute instead. It will be "
                   'removed in version 4.0.')
        self._check(lambda: Example().old, message)

    def test_no_until(self):
        message = ("The '_example_func5' function was deprecated in "
                   'version 1.0. It will be removed in a future version.')
        self._check(lambda: _example_func5(1, 2, 3), message)

    @pytest.mark.parametrize('alternative', [None, 'new_function'])
    def test_docstring_note(self, alternative):
        @deprecated('3.2', alternative=alternative, until='4.0')
        def old_function():
            """
            Old function.
            """

        @deprecated('3.2', alternative=alternative, until='4.0')
        class OldClass:
            """
            Old class.
            """

        use = '' if alternative is None else ' Use new_function instead.'
        note = ('.. deprecated:: 3.2\n    This function was deprecated in '
                f'version 3.2 and will be removed in version 4.0.{use}\n')
        assert note in old_function.__doc__
        assert note in OldClass.__doc__
        assert "'old_function'" not in old_function.__doc__
        assert "'OldClass'" not in OldClass.__doc__

    def test_docstring_note_class_with_new(self):
        """
        Test that the docstring of ``__init__`` is not changed for a
        class that defines ``__new__``, which is deprecated instead.
        """
        @deprecated('3.2', until='4.0')
        class OldClass:
            """
            Old class.
            """

            def __new__(cls):
                """
                Make the instance.
                """
                return super().__new__(cls)

            def __init__(self):
                """Initialize the instance."""

        note = ('.. deprecated:: 3.2\n    This function was deprecated in '
                'version 3.2 and will be removed in version 4.0.\n')
        assert note in OldClass.__doc__
        assert note in OldClass.__new__.__doc__
        assert OldClass.__init__.__doc__ == 'Initialize the instance.'
        message = ("The 'OldClass' class was deprecated in version 3.2. It "
                   'will be removed in version 4.0.')
        self._check(OldClass, message)


def test_deprecated_attribute():
    class Thing:
        new = 1
        old = deprecated_attribute('old', 'new', '3.2', until='4.0')

    thing = Thing()
    match = "'old' attribute was deprecated in version 3.2"
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        assert thing.old == 1
    with pytest.warns(PhotutilsDeprecationWarning, match=match):
        thing.old = 5
    assert thing.new == 5


class TestDeprecatedDimensionlessArray:
    """
    Tests for the plain array that still answers the attributes of a
    dimensionless Quantity with a deprecation warning.
    """

    @pytest.fixture(autouse=True)
    def setup(self):
        self.values = np.array([0.5, 0.25, 2.0])
        self.array = DeprecatedDimensionlessArray(
            self.values, name='ellipticity', since='3.2', until='4.0')
        self.match = ("The 'ellipticity' property is a plain array.*"
                      '{!r}.*deprecated in version 3.2.*version 4.0')

    def test_plain_array(self):
        """
        Test that the array behaves as a plain float array.
        """
        array = self.array
        assert isinstance(array, np.ndarray)
        assert not isinstance(array, u.Quantity)
        assert array.shape == (3,)
        assert array.dtype == float
        assert_array_equal(array, self.values)
        assert_array_equal(np.asarray(array), self.values)
        assert_array_equal(array * 2, 2 * self.values)
        assert_array_equal(np.sqrt(array), np.sqrt(self.values))
        assert_array_equal(array[1:], self.values[1:])
        assert_array_equal(array < 1, self.values < 1)
        assert array.mean() == self.values.mean()
        assert [float(item) for item in array] == list(self.values)
        assert f'{array[0]:.2f}' == '0.50'

    def test_value(self):
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('value')):
            value = self.array.value
        assert type(value) is np.ndarray
        assert_array_equal(value, self.values)

    def test_unit(self):
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('unit')):
            unit = self.array.unit
        assert unit == u.dimensionless_unscaled

    def test_to_value(self):
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to_value')):
            value = self.array.to_value()
        assert type(value) is np.ndarray
        assert_array_equal(value, self.values)

        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to_value')):
            value = self.array.to_value(u.percent)
        assert_allclose(value, 100 * self.values)

    def test_to(self):
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to')):
            value = self.array.to(u.percent)
        assert isinstance(value, u.Quantity)
        assert value.unit == u.percent
        assert_allclose(value.value, 100 * self.values)

    def test_conversion_arguments(self):
        """
        Test that the conversion methods accept the arguments of the
        Quantity methods.
        """
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to')):
            value = self.array.to(u.percent, equivalencies=[], copy=False)
        assert value.unit == u.percent
        assert_allclose(value.value, 100 * self.values)

        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to_value')):
            value = self.array.to_value(unit=u.percent, equivalencies=[])
        assert_allclose(value, 100 * self.values)

    def test_conversion_views(self):
        """
        Test that the conversion methods return a view of the array
        where those of a Quantity do, and a copy otherwise.
        """
        array = self.array
        unit = u.dimensionless_unscaled
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to_value')):
            assert np.shares_memory(array.to_value(), array)
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to')):
            assert np.shares_memory(array.to(unit, copy=False), array)

        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to')):
            assert not np.shares_memory(array.to(unit), array)
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('to_value')):
            assert not np.shares_memory(array.to_value(u.percent), array)

    def test_scalar_item(self):
        """
        Test that an element still answers the Quantity attributes, as
        the element of a Quantity does.
        """
        item = self.array[0]
        assert isinstance(item, DeprecatedDimensionlessArray)
        assert item.shape == ()
        assert float(item) == 0.5
        assert item == 0.5
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('value')):
            assert item.value == 0.5

    def test_hash(self):
        """
        Test that an element is hashable, as the element of a Quantity
        and a NumPy scalar are, and that an array is not.
        """
        array = self.array
        assert hash(array[0]) == hash(0.5)
        assert set(array) == set(self.values)
        assert {array[1]: 'b'}[0.25] == 'b'

        # An element that is not a number is hashable too
        assert set(array.astype(str)) == {'0.5', '0.25', '2.0'}

        match = "unhashable type: 'DeprecatedDimensionlessArray'"
        with pytest.raises(TypeError, match=match):
            hash(array)

    def test_hash_nan(self):
        """
        Test that the hash of a NaN element is that of the element
        itself, as for a NumPy scalar, so that the element is found in
        a set that holds it.
        """
        array = DeprecatedDimensionlessArray(
            np.array([np.nan, 0.5]), name='ellipticity', since='3.2',
            until='4.0')
        item = array[0]
        assert hash(item) == object.__hash__(item)
        members = {item, array[1]}
        assert item in members

    def test_round(self):
        """
        Test that an element can be rounded with the round function, as
        the element of a Quantity and a NumPy scalar can, and that an
        array cannot.
        """
        array = self.array
        result = round(array[1], 1)
        assert type(result) is DeprecatedDimensionlessArray
        assert result.shape == ()
        assert result == 0.2
        with pytest.warns(PhotutilsDeprecationWarning,
                          match=self.match.format('value')):
            assert result.value == 0.2
        result = round(array[2])
        assert type(result) is int
        assert result == 2

        match = "DeprecatedDimensionlessArray doesn't define __round__"
        with pytest.raises(TypeError, match=match):
            round(array, 1)

    def test_round_decimals(self):
        """
        Test that an array that is rounded to any number of decimals
        keeps the deprecated attributes.

        NumPy returns a plain array for a nonzero number of decimals.
        """
        array = self.array
        expected = np.round(self.values, 1)
        for result in (np.round(array, 1), array.round(1),
                       array.round(decimals=1), np.round(array),
                       array.round()):
            assert type(result) is DeprecatedDimensionlessArray
            with pytest.warns(PhotutilsDeprecationWarning,
                              match=self.match.format('value')):
                assert type(result.value) is np.ndarray
        assert_array_equal(np.round(array, 1), expected)
        assert_array_equal(np.round(array), np.round(self.values))

        out = np.zeros(3)
        result = np.round(array, 1, out=out)
        assert result is out
        assert_array_equal(out, expected)

    def test_derived_arrays(self):
        """
        Test that slices and copies keep the deprecated attributes.
        """
        for array in (self.array[1:], self.array.copy(),
                      deepcopy(self.array), self.array * 2):
            with pytest.warns(PhotutilsDeprecationWarning,
                              match=self.match.format('value')):
                assert type(array.value) is np.ndarray

        array = pickle.loads(  # noqa: S301  # nosec B301
            pickle.dumps(self.array))
        assert_array_equal(array, self.values)
        with pytest.warns(PhotutilsDeprecationWarning, match="'value'"):
            assert_array_equal(array.value, self.values)

    def test_astropy_interoperability(self):
        """
        Test that astropy treats the array as a plain array and that
        its own attribute lookups do not emit the warning.
        """
        array = self.array
        quantity = np.array([1.0, 2.0, 4.0]) * u.pix
        for result in (quantity * array, array * quantity,
                       array * u.pix):
            assert type(result) is u.Quantity
            assert result.unit == u.pix
        assert_array_equal((quantity / array).value,
                           quantity.value / self.values)
        result = u.Quantity(array)
        assert type(result) is u.Quantity
        assert result.unit == u.dimensionless_unscaled

        for table_cls in (Table, QTable):
            column = table_cls({'ellipticity': array})['ellipticity']
            assert not isinstance(column, u.Quantity)
            assert column.unit is None
            assert_array_equal(column, self.values)

    def test_non_float_results(self):
        """
        Test that only the float results keep the deprecated
        attributes.

        A comparison of a Quantity is a plain boolean array, so a
        comparison of the array is one too.
        """
        array = self.array
        for result in (array < 1, array == 0.5, np.isnan(array)):
            assert type(result) is np.ndarray
            assert result.dtype == bool
        assert_array_equal(array < 1, self.values < 1)
        assert type(array[0] < 1) is np.bool_

        for result in (array * 2, np.sqrt(array), -array):
            assert type(result) is DeprecatedDimensionlessArray
            assert result.dtype == float

    def test_numpy_functions_with_quantity(self):
        """
        Test that the NumPy functions keep the unit of a Quantity
        that is input after the array or after a mask made from the
        array.
        """
        array = self.array
        major = np.array([3.0, 4.0, 5.0]) * u.pix
        minor = np.array([1.0, 2.0, 3.0]) * u.pix
        ratio = major / minor

        with warnings.catch_warnings():
            warnings.simplefilter('error')

            result = np.where(array > 0.3, major, minor)
            assert type(result) is u.Quantity
            assert result.unit == u.pix
            assert_array_equal(result.value, [3.0, 2.0, 5.0])

            result = np.interp(array, np.sort(array), major)
            assert type(result) is u.Quantity
            assert result.unit == u.pix
            assert_array_equal(result.value, [4.0, 3.0, 5.0])

            for result in (np.concatenate([array, ratio]),
                           np.append(array, ratio)):
                assert type(result) is u.Quantity
                assert result.unit == u.dimensionless_unscaled
                assert_array_equal(result.value[:3], self.values)
                assert_array_equal(result.value[3:], ratio.value)

            # The array is dimensionless, as it was as a Quantity
            with pytest.raises(u.UnitConversionError):
                np.concatenate([array, major])

            # Without a Quantity the result is a plain array
            result = np.concatenate([array, array])
            assert type(result) is np.ndarray

    def test_astropy_conversion_calls(self):
        """
        Test that astropy's own calls of the conversion methods do not
        emit the warning.

        Astropy calls the ``to_value`` method of the arrays that it
        combines with a Quantity.
        """
        array = self.array
        ratio = np.array([1.0, 0.25, 4.0]) * u.dimensionless_unscaled

        with warnings.catch_warnings():
            warnings.simplefilter('error')

            for result in (np.concatenate([ratio, array]),
                           np.append(ratio, array)):
                assert type(result) is u.Quantity
                assert result.unit == u.dimensionless_unscaled
                assert_array_equal(result.value[3:], self.values)

            result = ratio.copy()
            result[0] = array[0]
            result[1:] = array[1:]
            assert_array_equal(result.value, self.values)

            assert_array_equal(ratio == array, [False, True, False])
            assert_array_equal(np.isclose(ratio, array),
                               [False, True, False])

    def test_astropy_method_lookups(self):
        """
        Test that code in an astropy module finds none of the
        deprecated attributes, so that it treats the array as a plain
        array, while other code finds all of them.
        """
        def has_attribute(obj, name):
            return hasattr(obj, name)

        # The same function with the globals of an astropy module
        astropy_has_attribute = FunctionType(
            has_attribute.__code__, {'__name__': 'astropy.units.core'})

        with warnings.catch_warnings():
            warnings.simplefilter('error')
            for name in ('unit', 'value', 'to', 'to_value'):
                assert not astropy_has_attribute(self.array, name)
                assert not astropy_has_attribute(self.array[0], name)

        for name in ('to', 'to_value'):
            assert has_attribute(self.array, name)
