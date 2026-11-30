/* Interactive part of the fleet telematics case. Plain JavaScript + Chart.js, from data.json (written
   by python -m fleet.cli export). Calculations live in core.js, checked against the Python originals. */
(function () {
  var root = document.getElementById('flt-app');
  if (!root) return;
  var PT = (document.documentElement.lang || '').toLowerCase().indexOf('pt') === 0;
  var CORE = window.FleetCore;
  var ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  var T = PT ? {
    tabs: ['Simulador de economia', 'Viagem a viagem', 'Manutenção', 'Câmera: olhos e PERCLOS', 'Planejador de experimento'],
    loading: 'Carregando...', now: 'Perfil atual', target: 'Perfil com treinamento',
    brake: 'Freadas bruscas por 100 km', accel: 'Arrancadas bruscas por 100 km', idle: 'Marcha lenta (% do tempo)', over: 'Acima de 113 km/h (% do tempo em movimento)',
    trucks: 'Caminhões', km: 'km por caminhão por mês', base: 'Consumo no perfil de referência (L/100 km)', price: 'Diesel S10 (ANP, semana até ',
    national: 'Média Brasil', l100now: 'Consumo previsto hoje', l100tgt: 'Consumo previsto com treinamento', costNow: 'Diesel por mês hoje',
    saving: 'Economia por mês', perYear: 'por ano', series: 'Diesel S10, preço médio de revenda no Brasil (R$/L, ANP)',
    note1: 'Efeitos medidos em carros de passeio (VED), dentro do mesmo veículo, e aplicados aqui como variação percentual do consumo do caminhão. É uma ordem de grandeza para priorizar o treinamento, não uma promessa de economia: o planejador de experimento mostra como medir de verdade.',
    trip: 'Viagem (período fora do tempo, ago a nov de 2018)', speed: 'Velocidade (km/h)', time: 'Segundos desde a partida',
    path: 'Trajeto (km a leste e ao norte do centro da viagem, sem mapa)', ev: 'Eventos', hb: 'freada brusca', ha: 'arrancada brusca',
    measured: 'Consumo medido', model: 'Previsão do modelo', profile: 'Perfil da viagem',
    thr: 'Limiar de alerta (probabilidade de falha em 48 unidades de tempo)', alerts: 'Caminhões alertados', caught: 'Falhas pegas a tempo',
    missed: 'Falhas perdidas', falseA: 'Alertas sem falha', chCost: 'Custo da regra do desafio', vsAll: 'alertar todos: ', vsNone: 'nunca alertar: ',
    yourCost: 'Seus custos', insp: 'R$ por inspeção', brk: 'R$ por quebra na estrada', money: 'Custo nas suas contas', costCurve: 'Custo total na validação por limiar',
    chosen: 'limiar escolhido só com o treino', of: 'de', trucksV: 'caminhões na validação',
    eyAcc: 'Acerto em pessoas que o modelo não viu', eyTpr: 'Olho fechado detectado', eyFpr: 'Olho aberto dado como fechado', eyBase: 'Regressão logística nos pixels',
    eyMdl: 'Modelo no aparelho', eyKb: 'KB, int8', eyMs: 'ms por olho no processador', eyCond: 'Erros por condição (pessoas fora do treino)',
    eyMiss: 'Olho fechado perdido', eyFalse: 'Olho aberto dado como fechado', eySim: 'Simulador de PERCLOS (10 minutos de direção)',
    blinks: 'Piscadas por minuto', blinkMs: 'Duração da piscada (ms)', micro: 'Microcochilos por minuto', microS: 'Duração do microcochilo (s)',
    thrP: 'Limiar do alerta (PERCLOS)', win: 'Janela (s)', drv: 'Perfil de erro do motorista', perfect: 'Classificador perfeito',
    calib: 'Corrigir com a calibração do motorista', resample: 'Nova simulação', truePc: 'PERCLOS real', measPc: 'PERCLOS medido', corrPc: 'PERCLOS corrigido',
    alertMin: 'Minutos em alerta', realMin: 'pelo PERCLOS real: ', falseMin: 'Minutos de alerta falso', minutes: 'Minutos',
    person: 'pessoa', of: 'de', sortedFpr: 'ordenadas do menor para o maior erro em olho aberto',
    live: 'Câmera ao vivo', liveIntro: 'O rosto é localizado com o Face Landmarker da MediaPipe, os dois olhos são recortados e o modelo int8 decide aberto ou fechado. Tudo roda neste aparelho; nenhuma imagem sai daqui. O modelo foi treinado em imagens infravermelhas, e a webcam é de luz visível: espere mais erros, que é o que a calibração por motorista corrige.',
    webcam: 'Ligar a câmera', stop: 'Desligar a câmera', loadingModels: 'Carregando os modelos...', noFace: 'Rosto não encontrado',
    pClosed: 'Probabilidade de olho fechado', livePc: 'PERCLOS nos últimos 60 s', camErr: 'Não foi possível abrir a câmera: ',
    calib: 'Calibrar para mim', calOpen: function (s) { return 'Olhos abertos, olhando para a câmera: ' + s + ' s. No bipe, feche os olhos até ouvir dois bipes.'; },
    calClosed: function (s) { return 'Olhos fechados: ' + s + ' s'; },
    calOk: function (t, b) { return 'Calibrado: limiar de ' + t + ', que separa ' + b + ' dos quadros da calibração.'; },
    calFail: 'Não deu para separar olho aberto de fechado; tente com mais luz no rosto. Fica o limiar de 50%.',
    thrW: function (t, c) { return 'limiar ' + t + (c ? ', calibrado' : ', sem calibrar'); },
    pcNeedsCal: 'PERCLOS: aparece depois da calibração (sem ela, o limiar não vale para esta câmera)',
    eyNote: 'Treino na MRL Eye Dataset (84.898 imagens infravermelhas de 37 pessoas), com validação cruzada em que cada pessoa fica inteira de um lado. Com taxa de acerto TPR em olho fechado e de erro FPR em olho aberto, o PERCLOS medido é p·TPR + (1 − p)·FPR, não o p verdadeiro: um motorista que erra mais em olho aberto (óculos, reflexo) parece mais sonolento do que está.',
    xTitle: 'Outra câmera: Raspberry Pi 5, luz visível', xAuc: 'AUC em quadros de teste', xClosed: 'olhos fechados', xOpen: 'abertos', xDef: 'Limiar padrão (0,5)', xCal: 'Limiar recalibrado nesta câmera', xRates: 'detectados / alarmes falsos', closedW: 'fechado', openW: 'aberto',
    xNote: 'O modelo treinado só em imagens infravermelhas, sem nenhum ajuste, ainda ordena bem os olhos de uma câmera comum: AUC de 0,987. O que muda é a escala da probabilidade: com o limiar de 0,5 ele perde um terço dos olhos fechados e o PERCLOS sai baixo. Escolhendo o limiar nos quadros de treino da mesma câmera e das mesmas três pessoas, a detecção volta a 90%. É a calibração por câmera e por motorista que um produto em campo faz nos primeiros minutos de uso. Um limiar escolhido numa câmera não vale para outra: numa webcam de notebook, esse mesmo limiar marcou olhos abertos como fechados. Por isso a câmera ao vivo abaixo começa em 0,5 e o botão “Calibrar para mim” escolhe o limiar para você em seis segundos, pela mesma regra.',
    yes: 'sim', no: 'não', glasses: 'Óculos', reflections: 'Reflexo', sensor: 'Sensor', none: 'nenhum', low: 'baixo', high: 'alto',
    effect: 'Economia a detectar', perBranch: 'Caminhões por filial', weeks: 'Semanas de teste', branches: 'Filiais por braço',
    cvw: 'Variação semanal de um caminhão (CV)', cvb: 'Variação entre caminhões do mesmo modelo (CV)', icc: 'Parcela entre filiais (ICC)',
    power: 'Poder do teste', need: 'Filiais por braço para 80% de poder', needW: 'Semanas para 80% de poder (com as filiais escolhidas)',
    pcurve: 'Poder por número de filiais por braço', none: 'mais de 500', noneW: 'mais de 104',
    note5: 'Sorteio por filial: todos os caminhões de uma filial ficam no mesmo braço, para o treinamento de um motorista não contaminar o grupo de controle. Teste bilateral a 5%. Os CVs padrão vêm do VED.'
  } : {
    tabs: ['Savings simulator', 'Trip by trip', 'Maintenance', 'Camera: eyes and PERCLOS', 'Experiment planner'],
    loading: 'Loading...', now: 'Current profile', target: 'Profile after coaching',
    brake: 'Harsh braking per 100 km', accel: 'Harsh acceleration per 100 km', idle: 'Idling (% of time)', over: 'Above 113 km/h (% of moving time)',
    trucks: 'Trucks', km: 'km per truck per month', base: 'Consumption at the reference profile (L/100 km)', price: 'Diesel S10 (ANP, week to ',
    national: 'Brazil average', l100now: 'Predicted consumption today', l100tgt: 'Predicted consumption after coaching', costNow: 'Diesel per month today',
    saving: 'Saving per month', perYear: 'per year', series: 'Diesel S10, mean retail price in Brazil (R$/L, ANP)',
    note1: 'Effects measured on passenger cars (VED), within the same vehicle, and applied here as a percentage change in the truck\'s consumption. It is an order of magnitude for deciding where coaching pays, not a promised saving: the experiment planner shows how to measure it for real.',
    trip: 'Trip (out-of-time period, Aug to Nov 2018)', speed: 'Speed (km/h)', time: 'Seconds since departure',
    path: 'Path (km east and north of the trip centre, no map)', ev: 'Events', hb: 'harsh braking', ha: 'harsh acceleration',
    measured: 'Measured consumption', model: 'Model prediction', profile: 'Trip profile',
    thr: 'Alert threshold (probability of failure within 48 time units)', alerts: 'Trucks alerted', caught: 'Failures caught in time',
    missed: 'Failures missed', falseA: 'Alerts without a failure', chCost: 'Cost under the challenge rule', vsAll: 'alert everyone: ', vsNone: 'never alert: ',
    yourCost: 'Your costs', insp: 'R$ per inspection', brk: 'R$ per roadside breakdown', money: 'Cost in your figures', costCurve: 'Total validation cost by threshold',
    chosen: 'threshold chosen on training data only', of: 'of', trucksV: 'trucks in validation',
    eyAcc: 'Accuracy on people the model never saw', eyTpr: 'Closed eye detected', eyFpr: 'Open eye called closed', eyBase: 'Logistic regression on pixels',
    eyMdl: 'Model on the device', eyKb: 'KB, int8', eyMs: 'ms per eye on the CPU', eyCond: 'Errors by condition (people outside training)',
    eyMiss: 'Closed eye missed', eyFalse: 'Open eye called closed', eySim: 'PERCLOS simulator (10 minutes of driving)',
    blinks: 'Blinks per minute', blinkMs: 'Blink duration (ms)', micro: 'Microsleeps per minute', microS: 'Microsleep duration (s)',
    thrP: 'Alert threshold (PERCLOS)', win: 'Window (s)', drv: 'Driver error profile', perfect: 'Perfect classifier',
    calib: 'Correct with the driver\'s calibration', resample: 'New simulation', truePc: 'True PERCLOS', measPc: 'Measured PERCLOS', corrPc: 'Corrected PERCLOS',
    alertMin: 'Minutes in alert', realMin: 'by the true PERCLOS: ', falseMin: 'Minutes of false alert', minutes: 'Minutes',
    person: 'person', of: 'of', sortedFpr: 'sorted from fewest to most errors on open eyes',
    live: 'Live camera', liveIntro: 'The face is located with the MediaPipe Face Landmarker, both eyes are cropped and the int8 model decides open or closed. Everything runs on this device; no image leaves it. The model was trained on infrared images and a webcam sees visible light: expect more errors, which is what per-driver calibration corrects.',
    webcam: 'Turn the camera on', stop: 'Turn the camera off', loadingModels: 'Loading the models...', noFace: 'No face found',
    pClosed: 'Probability the eye is closed', livePc: 'PERCLOS over the last 60 s', camErr: 'Could not open the camera: ',
    calib: 'Calibrate for me', calOpen: function (s) { return 'Eyes open, looking at the camera: ' + s + ' s. At the beep, close your eyes until you hear two beeps.'; },
    calClosed: function (s) { return 'Eyes closed: ' + s + ' s'; },
    calOk: function (t, b) { return 'Calibrated: threshold ' + t + ', which separates ' + b + ' of the calibration frames.'; },
    calFail: 'Could not tell open from closed eyes; try with more light on the face. The threshold stays at 50%.',
    thrW: function (t, c) { return 'threshold ' + t + (c ? ', calibrated' : ', not calibrated'); },
    pcNeedsCal: 'PERCLOS: shown after calibration (without it, the threshold does not hold for this camera)',
    eyNote: 'Trained on the MRL Eye Dataset (84,898 infrared images of 37 people), cross-validated with every person entirely on one side. With a hit rate TPR on closed eyes and an error rate FPR on open eyes, the measured PERCLOS is p·TPR + (1 − p)·FPR, not the true p: a driver the model misreads more often with eyes open (glasses, reflections) looks drowsier than they are.',
    xTitle: 'Another camera: Raspberry Pi 5, visible light', xAuc: 'AUC on test frames', xClosed: 'closed eyes', xOpen: 'open', xDef: 'Default threshold (0.5)', xCal: 'Threshold recalibrated on this camera', xRates: 'detected / false alarms', closedW: 'closed', openW: 'open',
    xNote: 'Trained only on infrared images and not adjusted, the model still ranks the eyes of an ordinary camera well: AUC 0.987. What changes is the scale of the probability: at a threshold of 0.5 it misses a third of the closed eyes and PERCLOS comes out low. With the threshold chosen on the training frames of the same camera and the same three people, detection returns to 90%. This is the per-camera, per-driver calibration a product in the field does in its first minutes of use. A threshold chosen on one camera does not carry to another: on a laptop webcam this same threshold marked open eyes as closed. So the live camera below starts at 0.5, and “Calibrate for me” chooses the threshold for you in six seconds, by the same rule.',
    yes: 'yes', no: 'no', glasses: 'Glasses', reflections: 'Reflections', sensor: 'Sensor', none: 'none', low: 'low', high: 'high',
    effect: 'Saving to detect', perBranch: 'Trucks per branch', weeks: 'Weeks of trial', branches: 'Branches per arm',
    cvw: 'Week-to-week variation of one truck (CV)', cvb: 'Variation between trucks of the same model (CV)', icc: 'Share between branches (ICC)',
    power: 'Power of the test', need: 'Branches per arm for 80% power', needW: 'Weeks for 80% power (with the branches chosen)',
    pcurve: 'Power by number of branches per arm', none: 'more than 500', noneW: 'more than 104',
    note5: 'Randomised by branch: every truck of a branch is in the same arm, so coaching one driver does not leak into the control group. Two-sided test at 5%. The default CVs come from VED.'
  };
  var C = {a: '#0f766e', b: '#c2410c', c: '#2563eb', g: '#64748b', soft: 'rgba(15,118,110,.15)'};
  var B = ['harsh_brake_per_100km', 'harsh_accel_per_100km', 'idle_share', 'overspeed_share'];
  function fmt(x, d) { return Number(x).toLocaleString(PT ? 'pt-BR' : 'en-US', {minimumFractionDigits: d || 0, maximumFractionDigits: d || 0}); }
  function brl(x) { return 'R$ ' + fmt(x, 0); }
  function el(tag, attrs, html) { var e = document.createElement(tag); for (var k in (attrs || {})) e.setAttribute(k, attrs[k]); if (html != null) e.innerHTML = html; return e; }
  function control(parent, label, input, out) { var w = el('label', {class: 'flt-ctl'}); w.appendChild(el('span', {}, label)); w.appendChild(input); if (out) w.appendChild(out); parent.appendChild(w); return input; }
  function range(min, max, step, val) { return el('input', {type: 'range', min: min, max: max, step: step, value: val}); }
  function num(min, max, step, val) { return el('input', {type: 'number', min: min, max: max, step: step, value: val, inputmode: 'decimal'}); }
  function select(opts, val) { var s = el('select'); opts.forEach(function (o) { var op = el('option', {value: o[0]}, o[1]); if (String(o[0]) === String(val)) op.selected = true; s.appendChild(op); }); return s; }
  function card(parent, label) { var c = el('div', {class: 'flt-card'}); c.appendChild(el('div', {class: 'flt-card-l'}, label)); var v = el('div', {class: 'flt-card-v'}); c.appendChild(v); var s = el('div', {class: 'flt-card-s'}); c.appendChild(s); parent.appendChild(c); return {v: v, s: s}; }
  function canvas(p, cls) { var b = el('div', {class: cls || 'flt-chart'}); var c = el('canvas'); b.appendChild(c); p.appendChild(b); return c; }
  var charts = {};
  function draw(key, cv, cfg) { if (charts[key]) charts[key].destroy(); charts[key] = new Chart(cv, cfg); }

  root.appendChild(el('p', {}, T.loading));
  fetch(root.getAttribute('data-src')).then(function (r) { return r.json(); }).then(build).catch(function (e) { root.innerHTML = '<p>data.json: ' + e + '</p>'; });

  function build(D) {
    root.innerHTML = '';
    var nav = el('div', {class: 'flt-tabs'}); root.appendChild(nav);
    var fns = [savings, trips, maintenance, camera, planner];
    var panes = T.tabs.map(function (t, i) { var b = el('button', {type: 'button'}, t); nav.appendChild(b); var p = el('div', {class: 'flt-pane'}); root.appendChild(p); b.addEventListener('click', function () { show(i); }); return {b: b, p: p, done: false}; });
    function show(i) { panes.forEach(function (x, j) { x.p.style.display = i === j ? 'block' : 'none'; x.b.classList.toggle('on', i === j); }); if (!panes[i].done) { fns[i](panes[i].p, D); panes[i].done = true; } }
    show(0);
  }

  function savings(p, D) {
    var d = D.drive, A = D.anp;
    var grid = el('div', {class: 'flt-two'}); p.appendChild(grid);
    var g1 = el('fieldset', {class: 'flt-set'}, '<legend>' + T.now + '</legend>'), g2 = el('fieldset', {class: 'flt-set'}, '<legend>' + T.target + '</legend>');
    grid.appendChild(g1); grid.appendChild(g2);
    var spec = {harsh_brake_per_100km: [T.brake, 0, 150, 1, 1], harsh_accel_per_100km: [T.accel, 0, 250, 1, 1], idle_share: [T.idle, 0, 60, 1, 100], overspeed_share: [T.over, 0, 30, 0.5, 100]};
    var cur = {}, tgt = {};
    B.forEach(function (b) {
      var s = spec[b], o1 = el('output'), o2 = el('output');
      var start = b === 'overspeed_share' ? 0.05 : d.p90[b];
      cur[b] = control(g1, s[0], range(s[1], s[2], s[3], Math.round(start * s[4] / s[3]) * s[3]), o1); cur[b]._o = o1;
      tgt[b] = control(g2, s[0], range(s[1], s[2], s[3], Math.round(d.reference[b] * s[4] / s[3]) * s[3]), o2); tgt[b]._o = o2;
    });
    var ctl = el('div', {class: 'flt-ctls'}); p.appendChild(ctl);
    var nT = control(ctl, T.trucks, num(1, 100000, 1, 50));
    var nK = control(ctl, T.km, num(100, 50000, 100, 10000));
    var nB = control(ctl, T.base, num(5, 80, 0.5, 35));
    var opts = [['BR', T.national + ' R$ ' + fmt(A.national, 2)]].concat(A.states.map(function (s) { return [s.state, s.state + ' R$ ' + fmt(s.price, 2)]; }));
    var sP = control(ctl, T.price + A.week_end.split('-').reverse().join('/') + ')', select(opts, 'BR'));
    var cards = el('div', {class: 'flt-cards'}); p.appendChild(cards);
    var c1 = card(cards, T.l100now), c2 = card(cards, T.l100tgt), c3 = card(cards, T.costNow), c4 = card(cards, T.saving);
    p.appendChild(el('p', {class: 'flt-note'}, T.note1));
    var cv = canvas(p, 'flt-chart flt-short');
    draw('anp', cv, {type: 'line', data: {labels: A.series.map(function (x) { return x.week_end; }), datasets: [{label: T.series, data: A.series.map(function (x) { return x.price; }), borderColor: C.a, pointRadius: 0, borderWidth: 2}]},
      options: {responsive: true, maintainAspectRatio: false, animation: false, scales: {x: {ticks: {maxTicksLimit: 8}}, y: {title: {display: true, text: 'R$/L'}}}}});
    function prof(set) { var o = {}; B.forEach(function (b) { o[b] = +set[b].value / spec[b][4]; set[b]._o.textContent = fmt(+set[b].value, b === 'overspeed_share' ? 1 : 0) + (spec[b][4] === 100 ? '%' : ''); }); return o; }
    function upd() {
      var price = sP.value === 'BR' ? A.national : A.states.filter(function (s) { return s.state === sP.value; })[0].price;
      var s = CORE.scenario(+nB.value, d.effects, d.reference, prof(cur), prof(tgt), +nT.value, +nK.value, price);
      c1.v.textContent = fmt(s.l100_now, 1) + ' L/100 km'; c1.s.textContent = fmt(100 / s.l100_now, 2) + ' km/L';
      c2.v.textContent = fmt(s.l100_target, 1) + ' L/100 km'; c2.s.textContent = fmt(100 / s.l100_target, 2) + ' km/L';
      c3.v.textContent = brl(s.cost_now); c3.s.textContent = fmt(+nT.value * +nK.value * s.l100_now / 100, 0) + ' L';
      c4.v.textContent = brl(s.saving_month); c4.s.textContent = fmt(100 * s.saving_pct, 1) + '% · ' + brl(12 * s.saving_month) + ' ' + T.perYear;
    }
    p.querySelectorAll('input,select').forEach(function (c) { c.addEventListener('input', upd); }); upd();
  }

  function trips(p, D) {
    var R = D.trips;
    var ctl = el('div', {class: 'flt-ctls'}); p.appendChild(ctl);
    var sT = control(ctl, T.trip, select(R.map(function (r, i) { return [i, r.date + ' · ' + fmt(r.dist_km, 1) + ' km · ' + fmt(r.harsh_brake_per_100km, 0) + ' ' + (PT ? 'freadas/100 km' : 'brakes/100 km')]; }), Math.floor(R.length / 2)));
    var cards = el('div', {class: 'flt-cards'}); p.appendChild(cards);
    var c1 = card(cards, T.measured), c2 = card(cards, T.model), c3 = card(cards, T.profile), c4 = card(cards, T.ev);
    var cv = canvas(p), cv2 = canvas(p, 'flt-chart flt-square');
    function upd() {
      var r = R[+sT.value];
      c1.v.textContent = fmt(r.l100, 1) + ' L/100 km'; c1.s.textContent = fmt(r.dist_km, 1) + ' km · ' + fmt(r.duration_min, 0) + ' min · ' + fmt(r.oat, 0) + ' °C';
      c2.v.textContent = fmt(r.pred_l100, 1) + ' L/100 km'; c2.s.textContent = 'LightGBM';
      c3.v.textContent = fmt(100 * r.idle_share, 0) + '% ' + (PT ? 'parado' : 'idling'); c3.s.textContent = fmt(100 * r.share_highway, 0) + '% ' + (PT ? 'em via expressa' : 'on highways') + ' · ' + fmt(100 * r.overspeed_share, 1) + '% > 113 km/h';
      var nb = r.events.filter(function (e) { return e.type === 'brake'; }).length, na = r.events.length - nb;
      c4.v.textContent = nb + ' / ' + na; c4.s.textContent = T.hb + ' / ' + T.ha;
      var vAt = function (t) { var i = 0; while (i < r.t.length - 1 && r.t[i + 1] <= t) i++; return r.v[i]; };
      function evs(type) { return r.events.filter(function (e) { return e.type === type; }).map(function (e) { return {x: e.t, y: vAt(e.t)}; }); }
      draw('spd', cv, {type: 'scatter', data: {datasets: [
        {type: 'line', label: T.speed, data: r.t.map(function (t, i) { return {x: t, y: r.v[i]}; }), borderColor: C.g, pointRadius: 0, borderWidth: 1.5},
        {label: T.hb, data: evs('brake'), backgroundColor: C.b, pointRadius: 5},
        {label: T.ha, data: evs('accel'), backgroundColor: C.c, pointRadius: 5, pointStyle: 'triangle'}]},
        options: {responsive: true, maintainAspectRatio: false, animation: false, scales: {x: {title: {display: true, text: T.time}}, y: {min: 0, title: {display: true, text: T.speed}}}}});
      var span = Math.max.apply(null, r.x.map(Math.abs).concat(r.y.map(Math.abs))) * 1.05;
      draw('path', cv2, {type: 'scatter', data: {datasets: [
        {type: 'line', label: T.path, data: r.x.map(function (x, i) { return {x: x, y: r.y[i]}; }), borderColor: C.a, pointRadius: 0, borderWidth: 2},
        {label: T.hb, data: r.events.filter(function (e) { return e.type === 'brake'; }), backgroundColor: C.b, pointRadius: 5},
        {label: T.ha, data: r.events.filter(function (e) { return e.type === 'accel'; }), backgroundColor: C.c, pointRadius: 5, pointStyle: 'triangle'}]},
        options: {responsive: true, maintainAspectRatio: false, animation: false, scales: {x: {min: -span, max: span, title: {display: true, text: 'km'}}, y: {min: -span, max: span, title: {display: true, text: 'km'}}}}});
    }
    sT.addEventListener('input', upd); upd();
  }

  function maintenance(p, D) {
    var S = D.scania, cu = S.curve, n = cu.threshold.length;
    var ctl = el('div', {class: 'flt-ctls'}); p.appendChild(ctl);
    var o = el('output'), sT = control(ctl, T.thr, range(0, 1, 0.005, S.threshold), o);
    var nI = control(ctl, T.insp, num(0, 1e6, 100, 1500)), nBk = control(ctl, T.brk, num(0, 1e7, 1000, 40000));
    var cards = el('div', {class: 'flt-cards'}); p.appendChild(cards);
    var c1 = card(cards, T.alerts), c2 = card(cards, T.caught), c3 = card(cards, T.chCost), c4 = card(cards, T.money);
    var cv = canvas(p);
    function row(i) { var r = {}; for (var k = 0; k < 5; k++) { r['alert_' + k] = cu['alert_' + k][i]; r['quiet_' + k] = cu['quiet_' + k][i]; } return r; }
    function idx(t) { var best = 0; for (var i = 0; i < n; i++) if (Math.abs(cu.threshold[i] - t) < Math.abs(cu.threshold[best] - t)) best = i; return best; }
    function money(r) { var al = 0, miss = 0; for (var k = 0; k < 5; k++) al += r['alert_' + k]; for (var j = 1; j < 5; j++) miss += r['quiet_' + j]; return al * +nI.value + miss * +nBk.value; }
    function upd() {
      var i = idx(+sT.value), r = row(i), pos = S.positives_validation;
      var al = 0, ca = 0; for (var k = 0; k < 5; k++) al += r['alert_' + k]; for (var j = 1; j < 5; j++) ca += r['alert_' + j];
      o.textContent = fmt(cu.threshold[i], 3);
      c1.v.textContent = fmt(al, 0); c1.s.textContent = T.of + ' ' + fmt(S.validation_trucks, 0) + ' ' + T.trucksV + ' · ' + fmt(r.alert_0, 0) + ' ' + T.falseA.toLowerCase();
      c2.v.textContent = fmt(ca, 0) + ' / ' + fmt(pos, 0); c2.s.textContent = T.missed + ': ' + fmt(pos - ca, 0);
      c3.v.textContent = fmt(CORE.policyCost(r), 0); c3.s.textContent = T.vsAll + fmt(S.cost_all_alert, 0) + ' · ' + T.vsNone + fmt(S.cost_all_quiet, 0);
      c4.v.textContent = brl(money(r));
      var all = []; for (var q = 0; q < n; q++) all.push(money(row(q)));
      var bi = all.indexOf(Math.min.apply(null, all));
      c4.s.textContent = (PT ? 'mínimo com limiar ' : 'lowest at threshold ') + fmt(cu.threshold[bi], 3);
      draw('cost', cv, {type: 'line', data: {labels: cu.threshold, datasets: [
        {label: T.costCurve, data: cu.cost, borderColor: C.a, pointRadius: cu.threshold.map(function (_, q) { return q === i ? 6 : 0; }), pointBackgroundColor: C.b, borderWidth: 2},
        {label: T.chosen + ' (' + fmt(S.threshold, 3) + ')', data: cu.threshold.map(function (t) { return Math.abs(t - S.threshold) < 1e-9 ? cu.cost[idx(S.threshold)] : null; }), borderColor: C.c, backgroundColor: C.c, pointRadius: 7, pointStyle: 'triangle', showLine: false}]},
        options: {responsive: true, maintainAspectRatio: false, animation: false, scales: {x: {ticks: {maxTicksLimit: 11}, title: {display: true, text: T.thr}}, y: {title: {display: true, text: T.chCost}}}}});
    }
    [sT, nI, nBk].forEach(function (c) { c.addEventListener('input', upd); }); upd();
  }

  // seeded random numbers (mulberry32) for the PERCLOS simulator
  function rng(seed) { var a = seed >>> 0; return function () { a = (a + 0x6D2B79F5) >>> 0; var t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  // same construction as fleet.eyes.eye_stream: blinks and microsleeps start as Poisson events
  function eyeStream(minutes, fps, blinksPerMin, blinkS, microPerMin, microS, u) {
    var n = Math.round(minutes * 60 * fps), s = new Array(n).fill(0);
    [[blinksPerMin, blinkS], [microPerMin, microS]].forEach(function (rd) {
      var pr = rd[0] / (60 * fps), k = Math.max(1, Math.round(rd[1] * fps));
      for (var t = 0; t < n; t++) if (u() < pr) for (var j = t; j < Math.min(n, t + k); j++) s[j] = 1;
    });
    return s;
  }

  function camera(p, D) {
    var E = D.eyes, base = root.getAttribute('data-base'), S = E.cnn;
    var cards = el('div', {class: 'flt-cards'}); p.appendChild(cards);
    var k1 = card(cards, T.eyAcc), k2 = card(cards, T.eyTpr), k3 = card(cards, T.eyFpr), k4 = card(cards, T.eyMdl);
    k1.v.textContent = fmt(100 * S.accuracy, 1) + '%'; k1.s.textContent = 'AUC ' + fmt(S.auc, 3) + ' · ' + T.eyBase + ': ' + fmt(100 * E.pixel_baseline_by_person.accuracy, 1) + '%';
    k2.v.textContent = fmt(100 * S.tpr, 1) + '%'; k2.s.textContent = E.people + ' ' + (PT ? 'pessoas, ' : 'people, ') + fmt(E.images, 0) + (PT ? ' imagens' : ' images');
    k3.v.textContent = fmt(100 * S.fpr, 1) + '%'; k3.s.textContent = (PT ? 'pior décimo das pessoas: ' : 'worst tenth of people: ') + fmt(100 * E.per_person.fpr_q90, 0) + '%';
    k4.v.textContent = fmt(E.size_int8_kb, 0) + ' ' + T.eyKb; k4.s.textContent = fmt(E.latency_int8.median_ms, 2) + ' ' + T.eyMs;
    // errors by condition
    var cond = [], B = E.breakdown, lab = {no: T.no, yes: T.yes, none: T.none, low: T.low, high: T.high};
    [['glasses', T.glasses], ['reflections', T.reflections], ['sensor', T.sensor]].forEach(function (g) {
      Object.keys(B[g[0]]).forEach(function (k) { cond.push({l: g[1] + ': ' + (lab[k] || k), r: B[g[0]][k]}); });
    });
    var cv0 = canvas(p);
    draw('eyc', cv0, {type: 'bar', data: {labels: cond.map(function (c) { return c.l; }), datasets: [
      {label: T.eyMiss, data: cond.map(function (c) { return 100 * (1 - c.r.tpr); }), backgroundColor: C.b},
      {label: T.eyFalse, data: cond.map(function (c) { return 100 * c.r.fpr; }), backgroundColor: C.a}]},
      options: {responsive: true, maintainAspectRatio: false, animation: false, plugins: {title: {display: true, text: T.eyCond}},
        scales: {y: {beginAtZero: true, title: {display: true, text: '%'}}, x: {ticks: {autoSkip: false, maxRotation: 45, minRotation: 0}}}}});
    p.appendChild(el('p', {class: 'flt-note'}, T.eyNote));

    // another camera: Raspberry Pi 5, visible light
    var X = E.cross_camera;
    if (X) {
      p.appendChild(el('h4', {}, T.xTitle));
      var xc = el('div', {class: 'flt-cards'}); p.appendChild(xc);
      var x1 = card(xc, T.xAuc), x2 = card(xc, T.xDef), x3 = card(xc, T.xCal);
      x1.v.textContent = fmt(X.auc_testing, 3); x1.s.textContent = X.boxes_testing.closed + ' ' + T.xClosed + ', ' + X.boxes_testing.open + ' ' + T.xOpen;
      x2.v.textContent = fmt(100 * X.rates_default.tpr, 0) + '% / ' + fmt(100 * X.rates_default.fpr, 1) + '%';
      x2.s.textContent = T.xRates + ' · PERCLOS 10% → ' + fmt(100 * X.measured_at_10pct_default, 1) + '%';
      x3.v.textContent = fmt(100 * X.rates_calibrated.tpr, 0) + '% / ' + fmt(100 * X.rates_calibrated.fpr, 1) + '%';
      x3.s.textContent = T.xRates + ' · PERCLOS 10% → ' + fmt(100 * X.measured_at_10pct_calibrated, 1) + '%';
      p.appendChild(el('p', {class: 'flt-note'}, T.xNote));
    }

    // PERCLOS simulator
    p.appendChild(el('h4', {}, T.eySim));
    var ctl = el('div', {class: 'flt-ctls'}); p.appendChild(ctl);
    var o1 = el('output'), s1 = control(ctl, T.blinks, range(5, 30, 1, 15), o1);
    var o2 = el('output'), s2 = control(ctl, T.blinkMs, range(100, 500, 25, 250), o2);
    var o3 = el('output'), s3 = control(ctl, T.micro, range(0, 3, 0.1, 1.2), o3);
    var o4 = el('output'), s4 = control(ctl, T.microS, range(0.5, 5, 0.25, 2.5), o4);
    var o5 = el('output'), s5 = control(ctl, T.thrP, range(5, 40, 1, 15), o5);
    var o6 = el('output'), s6 = control(ctl, T.win, range(30, 180, 10, 60), o6);
    var ppl = E.people_errors || [];
    var o7 = el('output'), s7 = control(ctl, T.drv, range(0, ppl.length, 1, Math.round(ppl.length / 2)), o7);
    var cb = el('input', {type: 'checkbox'}); var cl = el('label', {class: 'flt-check'}); cl.appendChild(cb); cl.appendChild(document.createTextNode(' ' + T.calib)); ctl.appendChild(cl);
    var rb = el('button', {type: 'button', class: 'flt-btn'}, T.resample); ctl.appendChild(rb);
    var cs = el('div', {class: 'flt-cards'}); p.appendChild(cs);
    var q1 = card(cs, T.truePc), q2 = card(cs, T.measPc), q3 = card(cs, T.alertMin), q4 = card(cs, T.falseMin);
    var cv1 = canvas(p), seed = 7;
    function mean(a) { var s = 0, n = 0; a.forEach(function (v) { if (v !== null) { s += v; n++; } }); return n ? s / n : 0; }
    function sim() {
      var fps = 5, win = +s6.value, thr = +s5.value / 100, i = +s7.value;
      var prof = i === 0 ? {tpr: 1, fpr: 0} : ppl[i - 1];
      o1.textContent = s1.value; o2.textContent = s2.value; o3.textContent = fmt(+s3.value, 1); o4.textContent = fmt(+s4.value, 2);
      o5.textContent = s5.value + '%'; o6.textContent = s6.value;
      o7.textContent = i === 0 ? T.perfect : T.person + ' ' + i + ' ' + T.of + ' ' + ppl.length + ' (TPR ' + fmt(100 * prof.tpr, 0) + '%, FPR ' + fmt(100 * prof.fpr, 0) + '%)';
      var u = rng(seed), truth = eyeStream(10, fps, +s1.value, +s2.value / 1000, +s3.value, +s4.value, u);
      var obs = truth.map(function (c) { return c ? (u() < prof.tpr ? 1 : 0) : (u() < prof.fpr ? 1 : 0); });
      var pt = CORE.perclos(truth, fps, win), pm = CORE.perclos(obs, fps, win);
      if (cb.checked && i > 0) pm = pm.map(function (v) { return v === null ? null : CORE.correctedPerclos(v, prof.tpr, prof.fpr); });
      var minT = 0, minM = 0, minF = 0;
      for (var t = 0; t < pt.length; t++) { if (pt[t] === null) continue; var a = pt[t] >= thr, b = pm[t] >= thr; if (a) minT++; if (b) minM++; if (b && !a) minF++; }
      var toMin = 1 / (fps * 60);
      q1.v.textContent = fmt(100 * mean(pt), 1) + '%'; q1.s.textContent = '';
      q2.v.textContent = fmt(100 * mean(pm), 1) + '%'; q2.s.textContent = cb.checked && i > 0 ? T.corrPc : '';
      q3.v.textContent = fmt(minM * toMin, 1); q3.s.textContent = T.realMin + fmt(minT * toMin, 1);
      q4.v.textContent = fmt(minF * toMin, 1); q4.s.textContent = '';
      var lbl = [], d1 = [], d2 = [], d3 = [];
      for (var j = 0; j < pt.length; j += fps) { lbl.push(fmt(j / (fps * 60), 1)); d1.push(pt[j] === null ? null : 100 * pt[j]); d2.push(pm[j] === null ? null : 100 * pm[j]); d3.push(100 * thr); }
      draw('pc', cv1, {type: 'line', data: {labels: lbl, datasets: [
        {label: T.truePc, data: d1, borderColor: C.g, pointRadius: 0, borderWidth: 2},
        {label: cb.checked && i > 0 ? T.corrPc : T.measPc, data: d2, borderColor: C.b, pointRadius: 0, borderWidth: 2},
        {label: T.thrP, data: d3, borderColor: C.a, borderDash: [6, 4], pointRadius: 0, borderWidth: 1.5}]},
        options: {responsive: true, maintainAspectRatio: false, animation: false, plugins: {title: {display: true, text: T.eySim}},
          scales: {x: {title: {display: true, text: T.minutes}, ticks: {maxTicksLimit: 11}}, y: {beginAtZero: true, title: {display: true, text: 'PERCLOS %'}}}}});
    }
    [s1, s2, s3, s4, s5, s6, s7].forEach(function (s) { s.addEventListener('input', sim); }); cb.addEventListener('change', sim);
    rb.addEventListener('click', function () { seed++; sim(); }); sim();

    // live camera: MediaPipe Face Landmarker for the eyes, the int8 model for open or closed
    p.appendChild(el('h4', {}, T.live)); p.appendChild(el('p', {class: 'flt-note'}, T.liveIntro));
    var camBtn = el('button', {type: 'button', class: 'flt-btn'}, T.webcam); p.appendChild(camBtn);
    var calBtn = el('button', {type: 'button', class: 'flt-btn', style: 'display:none;margin-left:.5rem'}, T.calib); p.appendChild(calBtn);
    var view = el('div', {class: 'flt-view', style: 'display:none'}); p.appendChild(view);
    var video = el('video', {playsinline: '', muted: '', width: 240, height: 180}); view.appendChild(video);
    var right = el('div', {class: 'flt-probs'}); view.appendChild(right);
    var eyesBox = el('div', {class: 'flt-thumbs'}); right.appendChild(eyesBox);
    var crops = [0, 1].map(function () { var c = el('canvas', {width: 48, height: 48, class: 'flt-eye'}); eyesBox.appendChild(c); return c; });
    var stat = el('div', {class: 'flt-card-s'}); right.appendChild(stat);
    var pcv = el('div', {class: 'flt-card-v'}); right.appendChild(pcv);
    var calMsg = el('div', {class: 'flt-card-s'}); right.appendChild(calMsg);
    var MP = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/';
    var FACE = 'https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task';
    var session = null, lm = null, stream = null, timer = null, hist = [];
    var EYES = [[33, 133], [362, 263]];
    // a threshold chosen on one camera does not carry to another (the Raspberry Pi one marked open eyes as closed on a
    // laptop webcam), so the live camera starts at 0.5 and calibrates per person: 3 s open, 3 s closed, same rule as
    // fleet/eyes.py person_calibration (CORE.personCalibration)
    var THR = 0.5, calibrated = false, cal = null;
    function beep(ac, n) {
      if (!ac) return;
      try {
        for (var i = 0; i < n; i++) {
          var o = ac.createOscillator(), g = ac.createGain(); o.frequency.value = 880; g.gain.value = 0.15;
          o.connect(g); g.connect(ac.destination); o.start(ac.currentTime + i * 0.3); o.stop(ac.currentTime + i * 0.3 + 0.15);
        }
      } catch (e) { /* no sound: the countdown on screen still guides the open phase */ }
    }
    function calStep(pc) {
      var now = performance.now(), left = Math.max(1, Math.ceil((cal.end - now) / 1000));
      if (now >= cal.from) cal[cal.phase].push(pc);           // the first moments of each phase are skipped (eyes still moving)
      stat.textContent = cal.phase === 'open' ? T.calOpen(left) : T.calClosed(left);
      if (now < cal.end) return;
      if (cal.phase === 'open') { cal.phase = 'closed'; cal.from = now + 700; cal.end = now + 3700; beep(cal.ac, 1); return; }
      var r = CORE.personCalibration(cal.open, cal.closed, 0.75);
      beep(cal.ac, 2); cal = null; calBtn.disabled = false;
      if (r.ok) { THR = r.threshold; calibrated = true; hist = []; calMsg.textContent = T.calOk(fmt(100 * THR, 1) + '%', fmt(100 * r.balanced_accuracy, 0) + '%'); }
      else calMsg.textContent = T.calFail;
    }
    calBtn.addEventListener('click', function () {
      if (!stream || cal) return;
      var AC = window.AudioContext || window.webkitAudioContext, now = performance.now();
      cal = {phase: 'open', open: [], closed: [], from: now + 500, end: now + 3500, ac: AC ? new AC() : null};
      calBtn.disabled = true; calMsg.textContent = '';
    });
    function loadScript(src) { return new Promise(function (ok, bad) { var s = el('script', {src: src}); s.onload = ok; s.onerror = bad; document.head.appendChild(s); }); }
    function models() {
      if (session && lm) return Promise.resolve();
      return (window.ort ? Promise.resolve() : loadScript(ORT_URL + 'ort.min.js')).then(function () {
        ort.env.wasm.wasmPaths = ORT_URL; ort.env.wasm.numThreads = 1;
        return ort.InferenceSession.create(base + 'eyes_int8.onnx?v=1', {executionProviders: ['wasm']});
      }).then(function (s) { session = s; return import(MP + 'vision_bundle.mjs'); }).then(function (V) {
        return V.FilesetResolver.forVisionTasks(MP + 'wasm').then(function (fs) {
          return V.FaceLandmarker.createFromOptions(fs, {baseOptions: {modelAssetPath: FACE, delegate: 'CPU'}, runningMode: 'VIDEO', numFaces: 1});
        });
      }).then(function (f) { lm = f; });
    }
    function eyeTensor(pts, w, h) {
      var x = new Float32Array(2 * 48 * 48);
      EYES.forEach(function (ix, e) {
        var a = pts[ix[0]], b = pts[ix[1]], cx = (a.x + b.x) / 2 * w, cy = (a.y + b.y) / 2 * h;
        var side = 1.15 * Math.hypot((a.x - b.x) * w, (a.y - b.y) * h), c = crops[e], g = c.getContext('2d', {willReadFrequently: true});
        g.drawImage(video, cx - side / 2, cy - side / 2, side, side, 0, 0, 48, 48);
        var px = g.getImageData(0, 0, 48, 48), d = px.data;
        for (var i = 0; i < 48 * 48; i++) {
          var l = Math.round(0.299 * d[4 * i] + 0.587 * d[4 * i + 1] + 0.114 * d[4 * i + 2]);
          d[4 * i] = d[4 * i + 1] = d[4 * i + 2] = l; x[e * 48 * 48 + i] = (l / 255 - 0.5) / 0.5;
        }
        g.putImageData(px, 0, 0);
      });
      return new ort.Tensor('float32', x, [2, 1, 48, 48]);
    }
    function tick() {
      if (!video.videoWidth) return Promise.resolve();
      var r = lm.detectForVideo(video, performance.now());
      if (!r.faceLandmarks || !r.faceLandmarks.length) { stat.textContent = T.noFace; return Promise.resolve(); }
      var t0 = performance.now();
      return session.run({input: eyeTensor(r.faceLandmarks[0], video.videoWidth, video.videoHeight)}).then(function (o) {
        var z = o.logits.data, pc = 0;
        for (var e = 0; e < 2; e++) { var m = Math.max(z[2 * e], z[2 * e + 1]), a = Math.exp(z[2 * e] - m), b = Math.exp(z[2 * e + 1] - m); pc += a / (a + b) / 2; }
        if (cal) { calStep(pc); return; }
        if (calibrated) { hist.push(pc >= THR ? 1 : 0); if (hist.length > 600) hist.shift(); }
        stat.textContent = T.pClosed + ': ' + fmt(100 * pc, 1) + '% (' + (pc >= THR ? T.closedW : T.openW) + ', ' + T.thrW(fmt(100 * THR, 1) + '%', calibrated) + ') · ' + fmt(performance.now() - t0, 1) + ' ms';
        pcv.textContent = !calibrated ? T.pcNeedsCal : !hist.length ? '' :
          T.livePc + ': ' + fmt(100 * hist.reduce(function (s, v) { return s + v; }, 0) / hist.length, 0) + '%';
      });
    }
    function startCam() {
      camBtn.disabled = true; camBtn.textContent = T.loadingModels;
      models().then(function () { return navigator.mediaDevices.getUserMedia({video: {facingMode: 'user', width: 640, height: 480}, audio: false}); })
        .then(function (s) {
          stream = s; video.srcObject = s; video.play(); view.style.display = ''; camBtn.disabled = false; camBtn.textContent = T.stop; hist = [];
          calBtn.style.display = ''; calBtn.disabled = false;
          var busy = false;
          timer = setInterval(function () { if (busy) return; busy = true; tick().then(function () { busy = false; }, function () { busy = false; }); }, 100);
        }).catch(function (e) { camBtn.disabled = false; camBtn.textContent = T.webcam; stat.textContent = T.camErr + (e.name || e); view.style.display = ''; });
    }
    function stopCam() {
      if (timer) clearInterval(timer); timer = null; if (stream) stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; camBtn.textContent = T.webcam;
      cal = null; calBtn.style.display = 'none';
    }
    camBtn.addEventListener('click', function () { if (stream) stopCam(); else startCam(); });
  }

  function planner(p, D) {
    var d = D.drive;
    var ctl = el('div', {class: 'flt-ctls'}); p.appendChild(ctl);
    var oE = el('output'), sE = control(ctl, T.effect, range(1, 8, 0.5, 4), oE);
    var nM = control(ctl, T.perBranch, num(1, 500, 1, 15));
    var oW = el('output'), sW = control(ctl, T.weeks, range(1, 26, 1, 8), oW);
    var oK = el('output'), sK = control(ctl, T.branches, range(2, 60, 1, 10), oK);
    var nCw = control(ctl, T.cvw, num(0.01, 1, 0.001, d.cv_week.toFixed(3)));
    var nCb = control(ctl, T.cvb, num(0.01, 1, 0.001, d.cv_between.toFixed(3)));
    var oI = el('output'), sI = control(ctl, T.icc, range(0, 0.5, 0.01, 0.1), oI);
    var cards = el('div', {class: 'flt-cards'}); p.appendChild(cards);
    var c1 = card(cards, T.power), c2 = card(cards, T.need), c3 = card(cards, T.needW);
    var cv = canvas(p);
    p.appendChild(el('p', {class: 'flt-note'}, T.note5));
    function upd() {
      var e = +sE.value / 100, m = +nM.value, w = +sW.value, k = +sK.value, cw = +nCw.value, cb = +nCb.value, icc = +sI.value;
      oE.textContent = fmt(+sE.value, 1) + '%'; oW.textContent = w; oK.textContent = k; oI.textContent = fmt(icc, 2);
      var pw = CORE.power(e, k, m, w, cb, cw, icc, 0.05);
      c1.v.textContent = fmt(100 * pw, 0) + '%'; c1.s.textContent = fmt(2 * k * m, 0) + (PT ? ' caminhões, ' : ' trucks, ') + 2 * k + (PT ? ' filiais' : ' branches');
      c2.v.textContent = [3, 4, 5].map(function (x) { var r = CORE.branchesNeeded(x / 100, m, w, cb, cw, icc, 0.8, 0.05, 500); return x + '%: ' + (r === null ? T.none : r); }).join(' · ');
      c2.s.textContent = PT ? 'economia de 3%, 4% e 5%' : 'savings of 3%, 4% and 5%';
      var wk = CORE.weeksNeeded(e, k, m, cb, cw, icc, 0.8, 0.05, 104);
      c3.v.textContent = wk === null ? T.noneW : wk; c3.s.textContent = PT ? 'com a economia escolhida' : 'for the saving chosen';
      var ks = []; for (var q = 2; q <= 60; q++) ks.push(q);
      draw('pw', cv, {type: 'line', data: {labels: ks, datasets: [3, 4, 5].map(function (x, j) { return {label: x + '%', data: ks.map(function (q) { return 100 * CORE.power(x / 100, q, m, w, cb, cw, icc, 0.05); }), borderColor: [C.b, C.a, C.c][j], pointRadius: 0, borderWidth: 2}; })},
        options: {responsive: true, maintainAspectRatio: false, animation: false, plugins: {title: {display: true, text: T.pcurve}}, scales: {x: {title: {display: true, text: T.branches}, ticks: {maxTicksLimit: 12}}, y: {min: 0, max: 100, title: {display: true, text: '%'}}}}});
    }
    p.querySelectorAll('input').forEach(function (c) { c.addEventListener('input', upd); }); upd();
  }
})();
