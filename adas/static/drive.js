const root = document.getElementById('drive');
const id = root.dataset.id;
const $ = (name) => document.getElementById(name);
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, '0')}`;

function show(section) {
  for (const name of ['processing', 'failed', 'cockpit']) $(name).hidden = name !== section;
}

async function poll() {
  const response = await fetch(`/api/drives/${id}`);
  const { drive, events } = await response.json();
  if (drive.status === 'done') return openCockpit(drive, events);
  if (drive.status === 'failed') {
    $('failed-reason').textContent = drive.error;
    return show('failed');
  }
  show('processing');
  const percent = Math.round(drive.progress * 100);
  $('progress-bar').style.width = `${percent}%`;
  $('progress').setAttribute('aria-valuenow', percent);
  $('status-text').textContent = drive.status === 'queued' ? 'Waiting for another video to finish' : `${percent}% processed`;
  if (drive.status === 'processing') {
    const frame = await fetch(`/api/drives/${id}/preview.jpg`, { cache: 'no-store' });
    if (frame.status === 200) {
      const previous = $('preview').src;
      $('preview').src = URL.createObjectURL(await frame.blob());
      if (previous) URL.revokeObjectURL(previous);
    }
  }
  setTimeout(poll, 1000);
}

function openCockpit(drive, events) {
  show('cockpit');
  const player = $('player');
  player.src = `/api/drives/${id}/video`;
  const alerts = events.filter((e) => e.kind === 'alert' || e.kind === 'correction');
  const shown = events.filter((e) => e.kind !== 'review');
  const crop = (e) => (e.crop ? `/api/drives/${id}/crops/${e.crop}` : '');
  const seek = (t) => { player.currentTime = Math.max(0, t - 1); player.play(); };

  renderRoad(alerts, drive.duration_s, seek);
  renderLog(shown, events.filter((e) => e.kind === 'review'), crop, seek);
  renderMetrics(drive);

  let spokenUpTo = 0;
  let active = null;
  const update = () => {
    const t = player.currentTime;
    $('road-progress').style.width = `${(t / drive.duration_s) * 100}%`;
    const past = shown.filter((e) => e.time <= t);
    const lastLimit = past.at(-1);
    setLimit(lastLimit ? lastLimit.limit_after : null, past.some((e) => e.sign_id === 6 || e.sign_id === 32));
    const latest = alerts.filter((e) => e.time <= t).at(-1) ?? null;
    if (latest !== active) {
      active = latest;
      setAlert(latest, crop);
    }
  };

  player.addEventListener('timeupdate', () => {
    const t = player.currentTime;
    // Speak only on normal forward play, so scrubbing never fires a burst of alerts.
    if (!player.seeking && t >= spokenUpTo && t - spokenUpTo < 1) {
      alerts.filter((e) => e.time > spokenUpTo && e.time <= t).forEach(announce);
    }
    spokenUpTo = t;
    update();
  });
  player.addEventListener('seeked', () => {
    if ('speechSynthesis' in window) speechSynthesis.cancel();    // Drop speech for the part just left.
    spokenUpTo = player.currentTime;
    update();
  });

  $('delete').addEventListener('click', async () => {
    if (!confirm('Delete this drive and its results?')) return;
    await fetch(`/api/drives/${id}`, { method: 'DELETE' });
    location.href = '/';
  });
}

function setLimit(value, ended) {
  $('limit').dataset.empty = value === null;
  $('limit-value').textContent = value ?? '';
  $('limit-caption').textContent = value !== null ? 'Current speed limit' : ended ? 'Speed limit ended' : 'No limit seen yet';
}

function setAlert(event, crop) {
  const card = $('alert-card');
  card.dataset.severity = event?.severity ?? '';
  $('alert-text').textContent = event?.message ?? 'Press play. Alerts appear here.';
  const image = $('alert-crop');
  image.hidden = !event?.crop;
  if (event?.crop) image.src = crop(event);
}

const audio = window.AudioContext ? new AudioContext() : null;

function chime(severity) {
  if (!audio) return;
  audio.resume();
  const count = severity === 'critical' ? 3 : 1;
  for (let i = 0; i < count; i += 1) {
    const start = audio.currentTime + i * 0.18;
    const tone = audio.createOscillator();
    const gain = audio.createGain();
    tone.frequency.value = severity === 'critical' ? 880 : 660;
    gain.gain.setValueAtTime(0.18, start);
    gain.gain.exponentialRampToValueAtTime(0.001, start + 0.15);
    tone.connect(gain).connect(audio.destination);
    tone.start(start);
    tone.stop(start + 0.16);
  }
}

function announce(event) {
  if (!$('voice').checked || !event.speech) return;
  chime(event.severity);
  if ('speechSynthesis' in window) {
    const line = new SpeechSynthesisUtterance(event.speech);
    line.lang = 'en-GB';
    speechSynthesis.speak(line);    // Queued, so a later alert never cuts off an earlier one.
  }
}

function renderRoad(alerts, duration, seek) {
  for (const event of alerts) {
    const mark = document.createElement('button');
    mark.className = 'marker';
    mark.dataset.severity = event.severity;
    mark.style.left = `${(event.time / duration) * 100}%`;
    mark.title = `${clock(event.time)} ${event.message}`;
    mark.setAttribute('aria-label', mark.title);
    mark.addEventListener('click', () => seek(event.time));
    $('road').append(mark);
  }
}

function renderLog(shown, review, crop, seek) {
  $('alert-empty').hidden = shown.length > 0;
  for (const event of shown) {
    const item = document.createElement('li');
    const button = document.createElement('button');
    button.dataset.severity = event.severity;
    if (event.kind === 'repeat') button.classList.add('is-repeat');
    const image = document.createElement('img');
    image.alt = '';
    image.src = crop(event);
    const time = document.createElement('time');
    time.textContent = clock(event.time);
    const text = document.createElement('span');
    text.textContent = event.kind === 'repeat' ? `${event.message} (repeat, not spoken)` : event.message;
    const confidence = document.createElement('span');
    confidence.className = 'confidence';
    confidence.textContent = `${Math.round(event.confidence * 100)}%`;
    button.append(image, time, text, confidence);
    button.addEventListener('click', () => seek(event.time));
    item.append(button);
    $('alert-list').append(item);
  }
  $('review-title').hidden = review.length === 0;
  for (const event of review) {
    const item = document.createElement('li');
    const image = document.createElement('img');
    image.alt = '';
    image.src = crop(event);
    const text = document.createElement('span');
    const guesses = event.alternatives.map((a) => `${a.sign} ${Math.round(a.confidence * 100)}%`);
    text.textContent = `${clock(event.time)} ${guesses.join(', ')}`;
    item.append(image, text);
    $('review-list').append(item);
  }
}

function renderMetrics(drive) {
  const m = drive.metrics;
  const seconds = (v) => (v === null ? 'None' : `${v} s`);
  const rows = [
    ['Warning before passing the sign', seconds(m.mean_warning_before_passing_s)],
    ['Time to confirm a sign', seconds(m.mean_time_to_confirm_s)],
    ['Sign detection, typical', m.detector.p50_ms === null ? 'None' : `${m.detector.p50_ms} ms`],
    ['Sign detection, slowest 5%', m.detector.p95_ms === null ? 'None' : `${m.detector.p95_ms} ms`],
    ['Sign reading, per sign', m.classifier_per_crop.p50_ms === null ? 'None' : `${m.classifier_per_crop.p50_ms} ms`],
    ['Frames handled per second', m.pipeline_fps],
    ['Speed against real time', `${m.speed_vs_realtime}×`],
  ];
  for (const [label, value] of rows) {
    const term = document.createElement('dt');
    term.textContent = label;
    const detail = document.createElement('dd');
    detail.textContent = value;
    $('metrics').append(term, detail);
  }
}

poll();
