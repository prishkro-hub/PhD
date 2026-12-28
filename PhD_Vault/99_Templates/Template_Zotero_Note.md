---
type: literature
citekey: "{{citekey}}"
authors: "{{authors}}"
year: {{date | format("YYYY")}}
journal: "{{publicationTitle}}"
doi: "{{DOI}}"
status: unread
tags:
  - lit
---

# {{title}}

## Bibliographic & Access Info
- **Title:** {{title}}
- **Authors:** {{authors}}
- **Journal / Year:** {{publicationTitle}} ({{date | format("YYYY")}})
- **DOI / URL:** {{DOI}} | {{url}}
- **Zotero Item:** [Open in Zotero]({{desktopURI}})
- **PDF (Zotero Reader):** {% for attachment in attachments | filterby("path", "endswith", ".pdf") %}[Annotate in Zotero](zotero://open-pdf/library/items/{{attachment.itemKey}}) | [Local File](file:///{{attachment.path | replace("\\", "/") | replace(" ", "%20")}}){% endfor %}
- **Related Project:** [[01_Projects/26-11_Yaniv_Rosen/_Project_Overview|26-11_Yaniv_Rosen]]

{% persist "notes" %}
- **Related Derivations:** 

---

## Core Takeaway (3-Sentence Summary)
1. **Problem / System Studied:** 
2. **Method / Model Used:** 
3. **Main Result & Relevance to My PhD:** 

## Physical System & Experimental Parameters
- **Material / Substrate / Resonator Type:** 
- **Frequency Range:** 
- **Temperature / Power / Bias Regime:** 
- **Key Extracted Parameters:** *(e.g., $Q_i$, $\tan\delta_0$, $p_\tau$, $p_S$, $\Gamma_\tau$, $\Gamma_S$)*

## Key Equations & Models
- **Equation / Model:**
  $$
  % Key analytical expression or fit function
  $$
- **Assumptions & Regime of Validity:** 

## Follow-Up Actions
- [ ] Compare reported parameters against our fit results #lit/followup
{% endpersist %}

---

## Extracted PDF Highlights & Notes
{% macro renderAnnotation(annotation, calloutType, calloutLabel) -%}
> [!{{calloutType}}] {{calloutLabel}} ([p. {{annotation.pageLabel}}](zotero://open-pdf/library/items/{{annotation.attachment.itemKey}}?page={{annotation.pageLabel}}&annotation={{annotation.id}}))
{%- if annotation.annotatedText %}
> "{{annotation.annotatedText | replace("\n", "\n> ")}}"
{%- endif %}
{%- if annotation.imageRelativePath %}
> ![[{{annotation.imageRelativePath}}]]
{%- endif %}
{%- if annotation.comment %}
> - **Note:** {{annotation.comment | replace("\n", "\n> ")}}
{%- endif %}
{%- endmacro %}

{% persist "annotations" %}
{% set newAnnotations = annotations | filterby("date", "dateafter", lastImportDate) %}
{% if newAnnotations.length > 0 %}
### Imported on {{importDate | format("YYYY-MM-DD")}}

{% set yellow = newAnnotations | filterby("color", "startswith", "#ffd400") %}
{% set blue = newAnnotations | filterby("color", "startswith", "#2ea8e5") %}
{% set red = newAnnotations | filterby("color", "startswith", "#ff6666") %}

{% if yellow.length > 0 %}
#### Key Findings & Takeaways (Yellow)
{% for annotation in yellow %}
{{ renderAnnotation(annotation, "tip", "Key Finding") }}

{% endfor %}
{% endif %}

{% if blue.length > 0 %}
#### Methods, Models & Parameters (Blue)
{% for annotation in blue %}
{{ renderAnnotation(annotation, "info", "Method / Parameter") }}

{% endfor %}
{% endif %}

{% if red.length > 0 %}
#### Limitations, Caveats & Questions (Red)
{% for annotation in red %}
{{ renderAnnotation(annotation, "warning", "Caveat / Question") }}

{% endfor %}
{% endif %}
{% endif %}
{% endpersist %}