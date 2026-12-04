/* Settings' Connectors: a DAW, and a coding agent. Pure words and choices, so they can be
   tested without a browser. The page builds them with textContent only.

   The DAW steps say only what docs/PLAYING.md, docs/daw/logic.md, docs/design/daw.md and
   plume ableton's own messages say.
   The agent's message follows docs/agents.md. The page's band goes out on a port Plume makes
   of its own, called plume, that is there only while a take runs. */

/* The page's channels, the same for every DAW (src/plume/midiout.py). */
export const CHANNELS_LINE = 'Channels: 1\u00a0bass, 2\u00a0keys, 3\u00a0lead, 4\u00a0arp, 5\u00a0shimmer, 6\u00a0sub, 7\u00a0other, 10\u00a0drums.';

/* band.mid is written only when the band goes out as MIDI (realtime.py), so this is shown
   only while the switch is on. */
export const BAND_MID_LINE = 'Each take with this on also keeps band.mid, every note the band played, ready to drag into a DAW. Show files on the take finds it.';

/* What muting is for. On a room mic plume would hear the DAW's band as you. */
export const MUTE_LINE = 'Mute it to hear only your DAW. Use headphones or a plugged-in instrument, so plume does not hear the DAW as you.';

/* Start opens the take's screen and Settings gives way to it. So a DAW that can only see the
   plume input while a take runs gets its steps again on the take's screen, under "during". */
const SWITCH_THEN_START = 'Turn on Band plays through a DAW, below. Then press Start.';
const DURING_LEAD = function (what) {
  return 'The plume input is there only while a take runs, so you set ' + what + ' up during your first take. Steps 2 to 5 stay on the take\'s screen, under Details.';
};

/* Live records through daw.ableton (src/plume/daw/ableton.py, docs/design/daw.md), which talks
   to Live through AbletonOSC. A take started here with Ableton Live chosen and the band going
   out as MIDI makes Live record and stops it when the take ends (src/plume/guitake.py). plume
   ableton check still runs only from a terminal or the person's coding agent. */
export const ABLETON_TRACKS = ['Plume Bass', 'Plume Keys', 'Plume Lead', 'Plume Arp', 'Plume Shimmer', 'Plume Sub', 'Plume Other', 'Plume Drums'];

export const DAWS = [
  { id: 'ableton', name: 'Ableton Live', untried: 'Not yet tried with a real copy of Live.',
    lead: 'Plume makes Live record when you press Start. Steps 4 and 5 stay on the take\'s screen, under Details.', steps: [
    'Install AbletonOSC from github.com/ideoforms/AbletonOSC, as its own page says, and start Live again. Then in Live\'s Settings, under Link, Tempo & MIDI, choose AbletonOSC as a Control Surface.',
    'Make a MIDI track for each part, with an instrument on each, named exactly ' + ABLETON_TRACKS.slice(0, -1).join(', ') + ' and ' + ABLETON_TRACKS[ABLETON_TRACKS.length - 1] + '. Then ask your agent to run \u201Cplume ableton check\u201D. It only reads, and names what is missing.',
    SWITCH_THEN_START,
    'When you press Start, plume waits for the plume input, points each track at its channel, arms it, turns Live\'s metronome off, and records after the last clip. Count in once the take\'s screen says Live is recording. If it says Live does not list plume, in Live\'s Settings, under Link, Tempo & MIDI, turn Track on for the plume input. If it says the arrangement loop or punch in or out is on, turn that off in Live\'s transport bar and start again. The metronome stays off after the take.',
    'When you finish, press Stop here. Live stops recording once the band has finished.'
  ], during: { title: 'Record in Live', from: 4 } },
  { id: 'logic', name: 'Logic Pro', untried: 'Not yet tried in Logic.', lead: 'Set Logic up once, then follow the last step for each take.', steps: [
    'Make a project with eight software instrument tracks, one per part, each with an instrument.',
    'In each track\'s inspector, set MIDI In Channel to the part\'s channel. Leave MIDI In Port on All.',
    'Record-enable all eight tracks, so each plays only its own part. If the button is hidden: Track > Configure Track Header > Record Enable. If every track still plays every part, look in File > Project Settings > Recording for a setting that splits incoming MIDI by channel across record-enabled tracks, and turn it on.',
    'Save it with File > Save as Template. Then turn on Band plays through a DAW, below.',
    'For each take: open the template, press record in Logic, then press Start here. Plume does not press record for you. If Logic does not see plume, press Start here first, then open the project.'
  ], during: { title: 'In Logic', from: 0, steps: [
    'If Logic does not see plume, open the project now, while the take runs, then press record in Logic.',
    'When you finish, press Stop here, then press stop in Logic.'
  ] } },
  { id: 'other', name: 'Another DAW', untried: 'Not yet tried in a real DAW.', lead: DURING_LEAD('your DAW'), steps: [
    SWITCH_THEN_START,
    'In your DAW, choose the MIDI input called plume.',
    'Make a MIDI track for each part, listening on the part\'s channel.',
    'Put an instrument on each. Drums use General MIDI notes: kick 36, snare 38, closed hat 42.',
    'Arm the tracks to record what the band plays.'
  ], during: { title: 'Set up your DAW', from: 2 } }
];

/* What Plume can do with each DAW, said for every DAW so none is better or worse by luck.
   tests/test_daws.py fails when a DAW leaves one unsaid, and checks each yes against the code.
   has is yes, partial or no. A yes or partial says how; a partial or no says why in note, in
   plain words, and the page shows those notes under the DAW's steps (dawGaps).
     record       can Plume start the DAW's recording?
     sounds       can Plume switch a part's sound in the DAW?
     track_names  does Plume find the DAW's tracks by name?
     agent_steps  does the coding agent's message have steps for this DAW? */
export const DAW_CAPABILITIES = ['record', 'sounds', 'track_names', 'agent_steps'];

export const DAW_CAN = {
  ableton: {
    record: { has: 'yes', how: 'plume ableton start', note: 'Start on this page makes Live record when Ableton Live is your DAW. From a terminal, plume ableton start does the same.' },
    sounds: { has: 'no', note: 'Plume cannot switch sounds in Live yet. You choose each track\'s instrument.' },
    track_names: { has: 'yes', how: ABLETON_TRACKS.join(', ') },
    agent_steps: { has: 'yes', how: 'plume ableton' }
  },
  logic: {
    record: { has: 'no', note: 'Plume cannot start recording in Logic. You press record in Logic.' },
    sounds: { has: 'no', note: 'Plume cannot switch sounds in Logic yet. You choose each track\'s instrument.' },
    track_names: { has: 'no', note: 'Track names do not matter in Logic. Each track listens on its part\'s channel.' },
    agent_steps: { has: 'no', note: 'Your coding agent has no Logic steps. It can still steer the band.' }
  },
  other: {
    record: { has: 'no', note: 'Plume cannot start recording in your DAW. You press record there.' },
    sounds: { has: 'no', note: 'Plume cannot switch sounds in your DAW. You choose each track\'s instrument.' },
    track_names: { has: 'no', note: 'Track names do not matter. Each track listens on its part\'s channel.' },
    agent_steps: { has: 'no', note: 'Your coding agent has no steps for your DAW. It can still steer the band.' }
  }
};

/* The page's plain words for what Plume cannot do with a DAW, in the table's order. */
export function dawGaps(dawId) {
  const can = Object.prototype.hasOwnProperty.call(DAW_CAN, dawId) ? DAW_CAN[dawId] : null;
  if (!can) return [];
  return DAW_CAPABILITIES.filter(function (c) { return can[c] && can[c].has !== 'yes'; })
    .map(function (c) { return can[c].note; });
}

/* What the take's screen shows for a DAW: a title, the number its list starts at, and the steps.
   Steps numbered from "from" are the DAW's own steps from there on; from 0 means its own list. */
export function dawDuring(dawId) {
  const daw = dawOf(dawId);
  if (!daw || !daw.during) return null;
  const d = daw.during;
  return d.from ? { title: d.title, start: d.from, steps: daw.steps.slice(d.from - 1) }
                : { title: d.title, start: 1, steps: d.steps.slice() };
}

/* The DAW a stored word names, or null. Anything else stored is no choice at all. */
export function dawOf(id) {
  return DAWS.find(function (d) { return d.id === id; }) || null;
}

/* Home's gear line, after the input: where the band goes, if anywhere but plume. */
export function dawGear(choice, dawId) {
  if (choice !== 'out' && choice !== 'only') return '';
  const daw = dawOf(dawId), where = daw && daw.id !== 'other' ? daw.name : 'a DAW';
  return (choice === 'only' ? ', band as MIDI only, for ' : ', sending MIDI for ') + where;
}

/* The DAW row's own state, shown on it while it is closed. Plume sends MIDI and never checks
   the DAW, so the words say what Plume does and never that the DAW is connected. */
export function dawState(midiOn, problem, dawId) {
  if (problem) return 'Not on this computer';
  if (!midiOn) return 'Off';
  const daw = dawOf(dawId);
  return daw && daw.id !== 'other' ? 'Sending MIDI for ' + daw.name : 'Sending MIDI';
}

/* For the agent, pasted once. Its rules follow docs/agents.md: no take is started, and the tune
   is not ended, unless she asks. The install line is docs/dev/hardware-test.md's, word for word. */
export const AGENT_MESSAGE = [
  'You can steer plume, a live band I play with. I start each take in the Plume app, and you steer it.',
  '',
  'First check that plume is installed: run `plume --help`. If it is missing, install it with this line, from plume\'s hardware test guide:',
  '',
  "uv tool install --python 3.12 'plume-music[play,midi,notes] @ git+https://github.com/cyborg-garden/plume-music'",
  '',
  'The package called plume on PyPI is a different project. Your copy may be newer or older than my app. If it reads a cue word differently, tell me.',
  '',
  'Rules:',
  '',
  '- Never start a take, and never set PLUME_ALLOW_AUDIO, unless I ask you to in this conversation. A take makes real sound in the room.',
  '- End the tune only when I ask: the words take it out, wrap it up, last chorus and stop all end it.',
  '- End the take: `plume stop`, only when I ask you to stop it. It finishes the bar and keeps the recording.',
  '- Find the take: `plume sessions --json`. Each session has "socket" and "record_dir". No sessions means nothing is playing. Say so and wait. Plume finds the app\'s take in the system temp folder, under plume-sessions, so if you run in a sandbox with its own TMPDIR, it may see nothing. Tell me if so.',
  '- Steer: `plume cue "busier" --json`. Main words: busier, sparser, faster, slower, half time, double time, ritard, next section, previous section, go to the chorus, louder, quieter, darker, brighter, warmer, wet, dry, take it out. Common synonyms work too, and "too X" does the opposite of X. The "parsed" field of the --json reply says how plume read your words. A cue lands at the next phrase unless you add --at now, --at next-bar or --at next-section.',
  '- With more than one take running, name the one you mean: add `--socket <socket>` to plume cue, and stop it with `plume stop --pid <pid>`. Both come from `plume sessions --json`.',
  '- Ableton Live: `plume ableton check` only reads. `plume ableton start` makes Live record. It needs PLUME_ALLOW_AUDIO=1 for that one run, so run it only when I ask. `plume ableton stop` stops Live and turns record off.',
  '- The reply means the take queued the cue, not that the music changed. To see what happened, read <record_dir>/decisions.ndjson: a row with form.applied_cue set is where a cue landed, form.dropped_cue is one that ran out of time.',
  '- Watch: `plume watch <record_dir> --every 8 --changes-only` prints a JSON line as the take goes. Trust section, stage, key and chord. Trust a you_* field only when you_trusted names it.'
].join('\n');

/* Two things to ask once a take is playing. The second ends the tune, which is fine: she asked. */
export const AGENT_ASKS = ['make it busier after this verse', 'go to the chorus, then wrap it up'];
