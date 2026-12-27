{#
  Generates a month-end date spine on PostgreSQL (compatible with PG 16 & PG 18).
  Inclusive of both start_month_date and end_month_date.
#}
{% macro month_end_spine(start_month_date, end_month_date) -%}
    SELECT (d + INTERVAL '1 month' - INTERVAL '1 day')::date AS snapshot_date
    FROM generate_series(
        DATE '{{ start_month_date }}',
        DATE '{{ end_month_date }}',
        INTERVAL '1 month'
    ) AS d
{%- endmacro %}
