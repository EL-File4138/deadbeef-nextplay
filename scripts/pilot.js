const $ = id => document.getElementById(id);
const audio = $('audio');
let trial, busy = false, stream = false;
async function request(op, data = {}) {
  const response = await fetch('/' + op, {method:'POST', headers:{
    'Content-Type':'application/json', 'X-Pilot-Token':document.querySelector('meta[name="pilot-token"]').content
  }, body:JSON.stringify(data)});
  const result = await response.json();
  if (!response.ok) throw Error(result.error || 'Reload to resume.');
  return result;
}
function button(parent, text, click) {
  const b = document.createElement('button');
  b.textContent = text; b.onclick = click; parent.append(b);
}
function play(clips, finished = null) {
  const [slot, role] = clips.shift();
  audio.onended = clips.length ? () => play(clips, finished) : finished;
  audio.src = `/audio/${trial.query}/${slot}/${role}`;
  audio.hidden = false;
  audio.play().catch(e => { if (e.name !== 'AbortError') $('error').textContent = 'Press play to resume, or try another clip.'; });
}
async function advance(op, answer) {
  if (busy) return;
  busy = true; audio.hidden = true; audio.onended = null; audio.pause(); audio.removeAttribute('src'); audio.load(); $('error').textContent = '';
  try {
    if (answer) await request('answer', {query:trial.query, answer});
    trial = await request(op);
    render();
  } catch (e) { $('error').textContent = e.message; }
  finally { busy = false; }
}
function render() {
  const {phase, number, reason} = trial;
  const players = $('players'), actions = $('actions');
  players.replaceChildren(); actions.replaceChildren();
  const radio = phase === 'radio';
  if (phase === 'done') {
    $('phase').textContent = 'COMPARISONS COMPLETE'; $('prompt').textContent = 'Live NextPlay Radio';
    $('hint').textContent = 'Try nine transitions for a ten-track chain. Use short previews or stream full songs.';
    button(actions, 'Start radio', () => advance('radio')); return;
  }
  $('phase').textContent = radio ? `RADIO / TRANSITION ${number}` :
    phase === 'blind' ? `BLIND COMPARISON ${number} / 10` : `CALIBRATION ${number} / 9`;
  $('prompt').textContent = radio ? 'Does this transition fit?' : 'After X, which track better continues the mood?';
  $('hint').textContent = radio ? reason : 'Press ▶ X, A, B to hear three 10-second clips in order. The handoff buttons play the end of X followed by each opening.';
  for (const slot of radio ? ['X','A'] : ['X','A','B']) {
    const card = document.createElement('article'); players.append(card);
    button(card, `▶ ${slot} · body`, () => {stream = false; play([[slot,'body']]);});
    if (slot !== 'X') button(card, `X → ${slot} · handoff`, () => {stream = false; play([['X','outro'],[slot,'intro']]);});
  }
  if (radio) {
    const full = () => {stream = true; play([['A','full']], () => advance('radio','skip'));};
    button(actions, 'Stream full songs', full);
    button(actions, '▶ X → A · bodies', () => {stream = false; play([['X','body'],['A','body']]);});
    if (stream) full(); else play([['X','body'],['A','body']]);
    if (Number(number) > 9) $('hint').textContent += ' · Listening check complete. Continue if you like.';
  } else button(actions, '▶ X, A, B', () => play(['X','A','B'].map(s => [s,'body'])));
  const choices = radio ? {fit:'Fit', broke:'Broke', skip:'Next'} : {A:'A', B:'B', both:'Both fit', neither:'Neither fits', skip:'Skip / unsure'};
  for (const [value,label] of Object.entries(choices)) button(actions,label,() => advance(radio?'radio':'ask',value));
}
$('start').onclick = () => advance('ask');
