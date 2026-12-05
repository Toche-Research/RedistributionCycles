<!-- Describes what belongs in this directory. -->

# code/out

Everything the code produces. **This whole tree is generated** and is reproducible by rerunning the
scripts; nothing in it should be edited by hand.

| subdirectory | what it holds |
|---|---|
| `figures/` | figure PDFs, which the paper includes |
| `tables/` | table bodies, which the paper inputs |
| `macros/` | the computed numbers the paper quotes |
| `data/` | intermediate series and solution objects |

The outputs are committed deliberately, so the paper compiles without running anything first.
