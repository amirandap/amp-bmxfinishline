import '@fontsource/barlow-condensed/latin-600.css';
import '@fontsource/barlow-condensed/latin-700.css';
import './style.css';

import { setupBoard } from './board.js';
import { setupCalibration } from './calibration.js';
import { setupInspector } from './inspector.js';
import { setupLive } from './live.js';
import { setupProcess } from './process.js';
import { loadRaces, selectRace, setupRaces } from './races.js';
import { STEPS } from './results.js';
import { setupResults } from './results-view.js';
import { goTo, setupSteps } from './steps.js';
import { store } from './store.js';
import { setupVideo } from './video.js';

// The order matters for "select": state is reset before the views that show it render.
setupVideo();
setupCalibration();
setupBoard();
setupProcess();
setupInspector();
setupResults();
setupSteps();
setupLive();
setupRaces();

/** "#/<race>/<step>" survives a reload, so a refresh at the track doesn't lose your place. */
function openFromAddress() {
  const [, id, step] = location.hash.split('/');
  if (id && id === store.race?.id && STEPS.includes(step) && step !== 'create') goTo(step);
  else if (id) selectRace(id, step);
}

loadRaces().then(openFromAddress);
window.addEventListener('hashchange', openFromAddress);

// A held Enter key would press whatever comes up next: the next rider, or a dialog's button.
document.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && e.repeat && !e.target.matches('textarea')) e.preventDefault();
}, true);
