#!/usr/bin/env python
"""
SI Table: Epic Cosmos clinical data sources.

Generates a markdown table summarizing the Epic Cosmos query types
and diagnostic codes/test targets used for each pathogen.
"""

from IPython.display import display, Markdown


EPIC_SOURCES = [
    ("SARS-CoV-2", "ICD-10 diagnosis", "U07.*"),
    ("Influenza A", "Lab result (positive)", "Influenza A"),
    ("Influenza B", "Lab result (positive)", "Influenza B"),
    ("RSV", "ICD-10 diagnosis", "B97.4, J12.1, J20.5, J21.0"),
    ("HMPV", "ICD-10 diagnosis", "B97.81, J12.3, J21.1"),
    ("Norovirus", "ICD-10 diagnosis", "A08.11"),
    ("Rotavirus", "ICD-10 diagnosis", "A08.0"),
]


def generate_table():
    """Generate and display the Epic sources markdown table."""
    lines = [
        "| Pathogen | Query type | ICD-10 codes / test targets |",
        "|----------|-----------|---------------------------|",
    ]
    for pathogen, query_type, codes in EPIC_SOURCES:
        lines.append(f"| {pathogen} | {query_type} | {codes} |")

    md = "\n".join(lines)
    display(Markdown(md))
    return md


def run():
    return generate_table()


if __name__ == "__main__":
    print(generate_table())
