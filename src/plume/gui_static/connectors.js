/* Settings' Connectors: a DAW, and a coding agent. Pure words and choices, so they can be
   tested without a browser. The page builds them with textContent only.

   The DAW steps say only what docs/PLAYING.md, docs/daw/logic.md and docs/design/daw.md say.
   The agent's message follows docs/agents.md. The page's band goes out on a port Plume makes
   of its own, called plume, that is there only while a take runs. */

/* The page's channels, the same for every DAW (src/plume/midiout.py). */
export const CHANNELS_LINE = 'Channels: 1\u00a0bass, 2\u00a0keys, 3\u00a0lead, 4\u00a0arp, 5\u00a0shimmer, 6\u00a0sub, 7\u00a0other, 10\u00a0drums.';

/* Every page take records, so this holds for every DAW. */
export const BAND_MID_LINE = 'Every take also keeps band.mid, every note the band played, ready to drag into a DAW. Show files on the take finds it.';

/* What muting is for. On a room mic plume would hear the DAW's band as you. */
export const MUTE_LINE = 'Mute it to hear only your DAW. Use headphones or a plugged-in instrument, so plume does not hear the DAW as you.';

const SWITCH_ON = 'Turn on Band plays through a DAW, below, then press Start. The plume input is there while a take runs.';

export const DAWS = [
  { id: 'ableton', name: 'Ableton Live', untried: 'Not yet tried with a real copy of Live.', steps: [
    SWITCH_ON,
    'In Live, open Settings, then Link, Tempo & MIDI. On the plume input, turn Track on. Leave Sync and Remote off.',
    'Make a MIDI track for each part. Set MIDI From to plume and the part\'s channel, and Monitor to In.',
    'Put an instrument on each track. A Drum Rack on channel 10 already has kick, snare and hats in place.',
    'Arm the tracks to record what the band plays.'
  ] },
  { id: 'logic', name: 'Logic Pro', untried: 'Not yet tried in Logic.', steps: [
    SWITCH_ON + ' Open Logic after that, so it sees plume.',
    'Make a project with eight software instrument tracks, one per part, each with an instrument.',
    'In each track\'s inspector, set MIDI In Channel to the part\'s channel. Leave MIDI In Port on All.',
    'Record-enable all eight tracks, so each plays only its own part. If the button is hidden: Track > Configure Track Header > Record Enable.',
    'Save it with File > Save as Template. Press record in Logic yourself: plume does not press it for you.'
  ] },
  { id: 'other', name: 'Another DAW', untried: 'Not yet tried in a real DAW.', steps: [
    SWITCH_ON,
    'In your DAW, choose the MIDI input called plume.',
    'Make a MIDI track for each part, listening on the part\'s channel.',
    'Put an instrument on each. Drums use General MIDI notes: kick 36, snare 38, closed hat 42.',
    'Arm the tracks to record what the band plays.'
  ] }
];

/* The DAW a stored word names, or null. Anything else stored is no choice at all. */
export function dawOf(id) {
  return DAWS.find(function (d) { return d.id === id; }) || null;
}

/* Home's gear line, after the input: where the band goes, if anywhere but plume. */
export function dawGear(choice, dawId) {
  if (choice !== 'out' && choice !== 'only') return '';
  const daw = dawOf(dawId), where = daw && daw.id !== 'other' ? daw.name : 'a DAW';
  return (choice === 'only' ? ', band only through ' : ', band through ') + where;
}

/* The DAW row's own state, shown on it while it is closed. */
export function dawState(midiOn, problem, dawId) {
  if (problem) return 'Not on this computer';
  if (!midiOn) return 'Off';
  const daw = dawOf(dawId);
  return daw && daw.id !== 'other' ? 'On, ' + daw.name : 'On';
}

/* For the agent, pasted once. It never starts or ends a take: she does that in the app. */
export const AGENT_MESSAGE = [
  'You can steer plume, a live band I play with. I start and end each take in the Plume app. You only steer.',
  '',
  'First check that plume is installed: run `plume --help`. If it is missing, install it with `uv tool install --python 3.12`: the package plume-music, with the extras play, midi and notes, from the GitHub repository cyborg-garden/plume-music. The package called plume on PyPI is a different project.',
  '',
  'Rules:',
  '',
  '- Never start a take, never end one, and never set PLUME_ALLOW_AUDIO. A take makes real sound in the room.',
  '- Find the take: `plume sessions --json`. Each session has "socket" and "record_dir". No sessions means nothing is playing. Say so and wait.',
  '- Steer: `plume cue "busier" --json`. Main words: busier, sparser, faster, slower, half time, double time, ritard, next section, previous section, go to the chorus, louder, quieter, darker, brighter, warmer, wet, dry, take it out. Common synonyms work too, and "too X" does the opposite of X. The "parsed" field of the --json reply says how plume read your words. A cue lands at the next phrase unless you add --at now, --at next-bar or --at next-section.',
  '- The reply means the take queued the cue, not that the music changed. To see what happened, read <record_dir>/decisions.ndjson: a row with form.applied_cue set is where a cue landed, form.dropped_cue is one that ran out of time.',
  '- Watch: `plume watch <record_dir> --every 8 --changes-only` prints a JSON line as the take goes. Trust section, stage, key and chord. Trust a you_* field only when you_trusted names it.'
].join('\n');

/* Two things to ask once a take is playing. */
export const AGENT_ASKS = ['make it busier after this verse', 'go to the chorus, then wrap it up'];
