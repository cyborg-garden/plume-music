/* What the page does about its link and its key. Pure, so it can be tested without a browser. */

/* Which screen an address means. Anything else is home. */
export function routeOf(hash) {
  const found = /^#\/take\/([0-9a-f]{16})$/.exec(hash);
  if (found) return { name: 'take', id: found[1] };
  if (hash === '#/takes') return { name: 'takes' };
  if (hash === '#/live') return { name: 'live' };
  if (hash === '#/settings') return { name: 'settings' };
  if (hash === '#/settings/connectors') return { name: 'settings', section: 'connectors' };
  if (hash === '#/guide') return { name: 'guide', page: null };
  const page = /^#\/guide\/([a-z0-9-]{1,40})$/.exec(hash);
  if (page) return { name: 'guide', page: page[1] };
  return { name: 'home' };
}

/* Where a pinned take sends the page. Only a link just opened goes there: after that
   the address already says where the player is, and an empty one means home. */
export function pinnedRoute(cameByLink, pinned, address) {
  return cameByLink && pinned && !address ? '#/take/' + pinned : null;
}

/* The bridge refused this page. hasKey says whether this tab holds a key at all. A tab
   without one can ask Plume to open a fresh tab of its own: reopen says to offer that. */
export function lostWords(hasKey) {
  return hasKey ? {
    title: 'This page\'s link has stopped working.',
    text: 'Plume restarted, or a newer link was opened. Close this tab and open Plume again.',
    reopen: false
  } : {
    title: 'This tab has no key.',
    text: 'The key stays in the tab that opened Plume, so a second tab cannot use it. Open a new Plume tab here, or go back to the first one.',
    reopen: true
  };
}

/* What asking for a fresh tab came to. canOpen is false when this Plume has no browser to
   open a tab in, so asking again would never work. */
export function reopenWords(opened, canOpen = true) {
  if (opened) return 'Plume opened in a new tab. You can close this one.';
  return canOpen
    ? 'Plume could not open a new tab. Close this tab and open Plume again.'
    : 'This Plume cannot open a tab itself. Go back to the tab that opened it, or open Plume again.';
}

/* Quit, pressed. A take that is running is stopped by quitting, so the first press says so
   and only a second press, while armed, quits. */
export function quitStep(running, armed) {
  if (!running || armed) return { send: true, label: 'Quitting', note: '' };
  return { send: false, label: 'Stop the take and quit', note: 'A take is running. Quitting stops it first.' };
}

/* What the page says once Plume has closed. */
export function closedWords(stopped) {
  return {
    title: 'Plume has closed.',
    text: stopped === false
      ? 'The take is still ending. Your takes stay on this computer. You can close this tab.'
      : 'Your takes stay on this computer. You can close this tab.'
  };
}
