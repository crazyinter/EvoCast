# EvoCast LaTeX project

Self-contained, two-column LaTeX sources for the Bioinformatics submission.
The columns are set to approximately 86 mm as required by the journal. The
initial submission is Format-Free, so this standard `article`-based layout is
acceptable; after acceptance the sources can be dropped into the official OUP
authoring template.

## Files

- `main.tex` — main manuscript (structured abstract, sections, figures, tables).
- `supplementary.tex` — supplementary information, compiled separately.
- `refs.bib` — references (Oxford SCIMED-style numbered output via `unsrtnat`).
- `figures/` — figures used by the main manuscript.

## Compiling locally

A standard TeX Live or MiKTeX installation is required.

```
pdflatex main
bibtex main
pdflatex main
pdflatex main
```

For the supplementary document:

```
pdflatex supplementary
```

## Overleaf

Create a new project and upload this whole folder. The default `latexmk`
compiler handles the `pdflatex` + `bibtex` sequence automatically.

## Alt text

The accessibility alt text for each figure is included as a LaTeX comment
directly under the figure caption, prefixed `Alt text:`. Copy these strings
into the submission system; they are not printed in the PDF.

## Placeholders

The stable repository URL has been filled in as
`https://github.com/crazyinter/EvoCast`. Author names, affiliations, contact
email and funding details remain bracketed placeholders and must be completed
before submission.
