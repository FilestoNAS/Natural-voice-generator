# Voice bank

One folder per character, inside a category folder:

    voices/<boys|girls|men|women|animation>/<character_id>/
        reference.wav   5–10 s, one speaker, clean, no music or background noise
        profile.json    copy profile.example.json and edit

`character_id` is lowercase letters, digits and underscores; it is what the
Excel `character` column refers to. `native_language` must be the language
spoken in `reference.wav` (`nl`, `fr` or `en`).

Only use recordings you own or have permission to clone. For children's voices,
get a parent's or guardian's permission. Audio files here are git-ignored.
