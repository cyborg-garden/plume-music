# Training traces

`plume traces` turns takes into training data: one line per bar, saying what plume
believed, what the band chose, what the player did where plume could hear her, and
what came next. It reads the logs a take already writes. It opens no audio device and
changes nothing about how the band plays, so every take is already a source of traces.

```bash
plume traces ~/Music/Plume --out traces.ndjson
plume traces takes1/ duet.ndjson --out traces.ndjson --json
```

A path is a take folder, a folder of take folders, or a `plume simlead --decisions`
log. Without `--out` it says how many bars it found and writes nothing. The file it
writes is readable by its owner only, because it is a record of her playing.

## What a trace holds

Each line is one JSON object with `"schema": "plume.trace/1"`.

- `context`: style, whether the player chose it, key, whether the key is a guess,
  chord, section, tempo and entry stage, as plume had them going into the bar.
- `band`: density, level, the level of each role, the form's move, and a cue the form
  applied or dropped.
- `her`: whether she played, how busy she was, her timing, and the notes she played on
  keys. It is `null` where plume could not hear her.
- `cues`: the cues that arrived in this bar.
- `next`: the next bar's chord, section, band density, and whether and how busily she
  played.
- `outcome`: the cues of the next four bars, whether she stopped within them, and
  whether the take was kept or named.

## What stays out

The same rule as the take page holds. On a room mic with the band in, plume cannot
hear the player, so `her` is `null` on those bars and `outcome.her_stopped_ahead` is
`null`. A direct input, keys, and a mic with the band only in headphones count as
heard, until a take says the band reached that mic anyway.

Free text never reaches a trace: no reasons, no take names, no senders, and no cue
words that are not exactly a cue plume knows. Such a cue shows as `"other"`. Notes come
only from `midi.ndjson`, so a take on audio input has `"notes": null`.

Nobody has trained a model on these yet. The fields are the ones a small model would
need to guess the next bar or to rank the band's choices.
