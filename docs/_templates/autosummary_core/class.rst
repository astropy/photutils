{#
  A copy of the class template of sphinx-automodapi 0.22.1
  (sphinx_automodapi/templates/autosummary_core/class.rst). It has two
  changes. The attribute and method summaries of SourceCatalog are
  grouped by family, followed by the usual alphabetical summaries. The
  grouped summaries are written by _write_sourcecatalog_summaries in
  conf.py. The deprecated do_photometry method inherited from
  PixelAperture is not listed for the pill apertures, which were added
  after it was deprecated.
#}
{% if referencefile %}
.. include:: {{ referencefile }}
{% endif %}

{{ objname }}
{{ underline }}

.. currentmodule:: {{ module }}

.. autoclass:: {{ objname }}
   :show-inheritance:
   {% if noindex -%}
   :noindex:
   {%- endif %}

   {% if '__init__' in methods %}
     {% set caught_result = methods.remove('__init__') %}
   {% endif %}

   {% if fullname in ('photutils.aperture.PillAperture',
                      'photutils.aperture.PillAnnulus')
         and 'do_photometry' in methods %}
     {% set caught_result = methods.remove('do_photometry') %}
   {% endif %}

   {% block attributes_summary %}
   {% if attributes or properties %}
   {% if fullname == 'photutils.segmentation.SourceCatalog' %}

   .. include:: /api/photutils.segmentation.SourceCatalog.attributes.inc

   **All attributes (alphabetical)**
   {% else %}

   .. rubric:: Attributes Summary
   {% endif %}

   .. autosummary::
   {% for item in attributes %}
      ~{{ name }}.{{ item }}
   {%- endfor %}

   {% for item in properties %}
      ~{{ name }}.{{ item }}
   {%- endfor %}

   {% endif %}
   {% endblock %}

   {% block methods_summary %}
   {% if methods %}
   {% if fullname == 'photutils.segmentation.SourceCatalog' %}

   .. include:: /api/photutils.segmentation.SourceCatalog.methods.inc

   **All methods (alphabetical)**
   {% else %}

   .. rubric:: Methods Summary
   {% endif %}

   .. autosummary::
   {% for item in methods %}
      ~{{ name }}.{{ item }}
   {%- endfor %}

   {% endif %}
   {% endblock %}

   {% block attributes_documentation %}
   {% if attributes or properties%}

   .. rubric:: Attributes Documentation

   {% for item in attributes %}
   .. autoattribute:: {{ item }}
   {%- endfor %}

   {% for item in properties %}
   .. autoproperty:: {{ item }}
   {%- endfor %}

   {% endif %}
   {% endblock %}

   {% block methods_documentation %}
   {% if methods %}

   .. rubric:: Methods Documentation

   {% for item in methods %}
   .. automethod:: {{ item }}
   {%- endfor %}

   {% endif %}
   {% endblock %}
