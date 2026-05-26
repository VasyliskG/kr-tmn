import { C, FIELDS, SAL_MAX, TRAINING_RULES } from './hr-neural-net-data.js';

let model = null;
let ready = false;

const el = (id) => document.getElementById(id);
const dot = el('dot');
const statusTxt = el('statusTxt');
const trainBar = el('trainBar');
const lossTxt = el('lossTxt');

function buildModel() {
  const input = tf.input({ shape: [4] });
  const hidden = tf.layers.dense({ units: 5, activation: 'relu', name: 'hidden' }).apply(input);
  const salary = tf.layers.dense({ units: 1, activation: 'linear', name: 'salary' }).apply(hidden);
  const prob = tf.layers.dense({ units: 1, activation: 'sigmoid', name: 'prob' }).apply(hidden);
  const m = tf.model({ inputs: input, outputs: [salary, prob] });
  m.compile({ optimizer: tf.train.adam(0.02), loss: ['meanSquaredError', 'meanSquaredError'] });
  return m;
}

function makeData(n) {
  const X = [];
  const Ys = [];
  const Yp = [];

  for (let i = 0; i < n; i++) {
    const t = Math.random();
    const e = Math.random();
    const s = Math.random();
    const sk = Math.random();
    const [wt, we, wsk] = TRAINING_RULES.competenceWeights;
    const comp = wt * t + we * e + wsk * sk;
    let sal = TRAINING_RULES.salaryBase + TRAINING_RULES.salarySpan * comp + (Math.random() - 0.5) * TRAINING_RULES.salaryNoise;
    sal = Math.max(20, Math.min(SAL_MAX, sal));
    const prob = 1 / (1 + Math.exp(-TRAINING_RULES.probabilitySlope * (comp - TRAINING_RULES.probabilityCenter)));
    X.push([t, e, s, sk]);
    Ys.push([sal / SAL_MAX]);
    Yp.push([prob]);
  }

  return { xs: tf.tensor2d(X), ys: tf.tensor2d(Ys), yp: tf.tensor2d(Yp) };
}

async function train() {
  ready = false;
  el('retrain').disabled = true;
  dot.className = 'dot train';
  statusTxt.innerHTML = 'Навчання мережі на синтетичному наборі…';
  model = buildModel();
  const { xs, ys, yp } = makeData(500);
  const EPOCHS = 70;

  await model.fit(xs, [ys, yp], {
    epochs: EPOCHS,
    batchSize: 32,
    shuffle: true,
    callbacks: {
      onEpochEnd: (ep, logs) => {
        const p = Math.round(((ep + 1) / EPOCHS) * 100);
        trainBar.style.width = p + '%';
        lossTxt.textContent = 'loss ' + logs.loss.toFixed(4) + ' · ' + (ep + 1) + '/' + EPOCHS;
        return tf.nextFrame();
      }
    }
  });

  xs.dispose();
  ys.dispose();
  yp.dispose();
  ready = true;
  dot.className = 'dot ok';
  statusTxt.innerHTML = 'Мережу навчено — <b>готова до прогнозу</b>.';
  el('retrain').disabled = false;
  predict();
}

function dist(p, c) {
  return Math.sqrt((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2);
}

function classify(x1n, x2n) {
  const p = [x1n, x2n];
  let best = null;
  let bd = Infinity;
  const rows = [];

  for (const k in C) {
    const d = dist(p, C[k].c);
    rows.push([k, d]);
    if (d < bd) {
      bd = d;
      best = k;
    }
  }

  return { best, rows };
}

function predict() {
  const norm = [];

  document.querySelectorAll('.field').forEach((f, i) => {
    const inp = f.querySelector('input');
    const [, mn, mx] = FIELDS[i];
    const v = +inp.value;
    const nv = (v - mn) / (mx - mn);
    norm.push(nv);
    f.querySelector('.raw').textContent = v;
    f.querySelector('.nrm').textContent = 'norm ' + nv.toFixed(3);
  });

  const { best, rows } = classify(norm[0], norm[1]);
  const b = el('badge');
  b.className = 'badge ' + best;
  el('badgeTxt').textContent = best;
  el('badgeIc').textContent = C[best].ic;
  el('dist').innerHTML = rows.map(([k, d]) => {
    const win = k === best ? ' win' : '';
    return `<span class="${win.trim()}"><b>d → ${k.padEnd(12)}</b> = ${d.toFixed(3)}${k === best ? '  ◄ min' : ''}</span>`;
  }).join('');

  if (!ready || !model) return;

  tf.tidy(() => {
    const inp = tf.tensor2d([norm]);
    const [s, p] = model.predict(inp);
    let sal = s.dataSync()[0] * SAL_MAX;
    let prob = p.dataSync()[0];
    sal = Math.max(20, Math.min(SAL_MAX, sal));
    prob = Math.max(0, Math.min(1, prob));
    el('outSalary').textContent = sal.toFixed(1);
    el('outProb').textContent = (prob * 100).toFixed(1);
    el('gaugeSalary').style.width = ((sal - 20) / (SAL_MAX - 20) * 100) + '%';
    el('gaugeProb').style.width = (prob * 100) + '%';
  });
}

document.querySelectorAll('input[type=range]').forEach((i) => i.addEventListener('input', predict));
el('retrain').addEventListener('click', train);

window.addEventListener('load', async () => {
  if (typeof tf === 'undefined') {
    dot.className = 'dot err';
    statusTxt.innerHTML = 'Не вдалося завантажити TensorFlow.js з CDN — перевірте мережу/доступ до cdnjs.cloudflare.com.';
    predict();
    return;
  }

  predict();
  try {
    await train();
  } catch (e) {
    dot.className = 'dot err';
    statusTxt.textContent = 'Помилка навчання: ' + e.message;
  }
});