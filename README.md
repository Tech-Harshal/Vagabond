# vagabond

Musashi from Takehiko Inoue's *Vagabond*, redrawn in ASCII and kanji. Python, pygame-ce and numpy.

<img src="vagabond.jpg" width="320" alt="vagabond">

Strokes trace outward from his closed eyes and joined hands, then every cell slowly
"focuses" into the glyph that fits its shape best. His robe is written in the kanji of
the Dokkōdō, the precepts Musashi wrote shortly before he died in 1645. A vermilion sun
comes up behind him, then the page catches fire from his hands and the whole thing turns
into a manga page.

## The image

The source image is a panel from *Vagabond* by Takehiko Inoue. It isn't included here
since it isn't mine to share. To run this, save the panel of Musashi praying with his
eyes closed (736x798, white background) as `vagabond.jpg` next to `vagabond.py`.
The eye, hands and sword positions are set for that exact panel, so other images will
run but won't line up.


## How it works

Each cell is matched to an ASCII glyph by shape, not just brightness: six sampling circles
per cell give a shape vector, compared against the same vector for every glyph (the idea
comes from Alex Harri's write-up on ASCII rendering). Edges get direction glyphs from a
structure tensor. The burning edge is a noise-driven front with an ember ramp, flame
tongues at quarter resolution and sparks on top.

## License

The code is MIT. *Vagabond* and its art belong to Takehiko Inoue.
