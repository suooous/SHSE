# LNCS template provenance

`llncs.cls` and `splncs04.bst` are unchanged official BlockSys 2027 files.
They identify LNCS v2.25 (2026-09-03). The paper-root symlinks target them.

On 2026-11-28 the official archive was downloaded again from
https://blocksys.info/2027/blocksys2027_templates.zip and matched the saved
2026-11-21 archive byte for byte (SHA256
`b148b0670625c461572f8bd85a6bb5c40e5666223995d6a75389cc3184757331`).
The bundled sample uses `newtxtext` and `newtxmath[varvw]`; its PDF is Letter.
The general author guide still mentions CMR, whereas the v2.25 sample and
history explicitly introduce Times. This manuscript follows the current sample.

v31 explicitly selects A4 through the document class and preserves the default
122 x 193 mm text block and 8 mm text/float separation. It removes the prior
10 pt float separation and ragged-bottom overrides. The official class option
`orivec` preserves existing vector notation. `newtxtext[nofontspec]` selects the
sample PDF's Type 1 Times family consistently under the XeTeX-based Tectonic
engine; this supported option avoids automatic OpenType selection and enables
normal T1 hyphenation. No font scaling, margin override or PDF resizing is used.

Archive, original sample, source diff, layout probe and checks:
`../notes/official_template_v31_20261128/`.
