/* Interactive part of the fleet telematics case. Plain JavaScript + Chart.js, from data.json (written
   by python -m fleet.cli export). Calculations live in core.js, checked against the Python originals. */
(function () {
  var root = document.getElementById('flt-app');
  if (!root) return;
  var PT = (document.documentElement.lang || '').toLowerCase().indexOf('pt') === 0;
  var CORE = window.FleetCore;
  var ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  var T = PT ? {
    tabs: ['Simulador de economia', 'Viagem a viagem', 'Manutenção', 'Câmera', 'Planejador de experimento'],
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
    camIntro: 'O modelo (MobileNetV2, int8, ', camIntro2: ' MB) roda neste aparelho com onnxruntime-web. Nenhuma imagem sai daqui.',
    loadModel: 'Carregar o modelo', examples: 'Imagens de exemplo (fora do treino)', webcam: 'Ligar a câmera', stop: 'Desligar a câmera',
    latency: 'Latência no aparelho', ms: 'ms por imagem', cls: {safe_driving: 'Condução segura', turning: 'Fazendo curva', talking_phone: 'Falando ao telefone', texting_phone: 'Digitando no telefone', other_activities: 'Outras atividades'},
    camNote: 'Atenção: em sessões que não viu, este modelo acerta menos que chutar a classe mais comum, porque na base pública cada classe foi fotografada em sessões próprias e o cenário entrega a classe. A aba mostra a parte que roda no aparelho (carga, pré-processamento, inferência int8, latência), não um detector confiável. Não há classe de sonolência nesta base.',
    camErr: 'Não foi possível abrir a câmera: ', truth: 'rótulo',
    effect: 'Economia a detectar', perBranch: 'Caminhões por filial', weeks: 'Semanas de teste', branches: 'Filiais por braço',
    cvw: 'Variação semanal de um caminhão (CV)', cvb: 'Variação entre caminhões do mesmo modelo (CV)', icc: 'Parcela entre filiais (ICC)',
    power: 'Poder do teste', need: 'Filiais por braço para 80% de poder', needW: 'Semanas para 80% de poder (com as filiais escolhidas)',
    pcurve: 'Poder por número de filiais por braço', none: 'mais de 500', noneW: 'mais de 104',
    note5: 'Sorteio por filial: todos os caminhões de uma filial ficam no mesmo braço, para o treinamento de um motorista não contaminar o grupo de controle. Teste bilateral a 5%. Os CVs padrão vêm do VED.'
  } : {
    tabs: ['Savings simulator', 'Trip by trip', 'Maintenance', 'Camera', 'Experiment planner'],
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
    camIntro: 'The model (MobileNetV2, int8, ', camIntro2: ' MB) runs on this device with onnxruntime-web. No image leaves it.',
    loadModel: 'Load the model', examples: 'Example images (not used in training)', webcam: 'Turn the camera on', stop: 'Turn the camera off',
    latency: 'Latency on this device', ms: 'ms per image', cls: {safe_driving: 'Safe driving', turning: 'Turning', talking_phone: 'Talking on the phone', texting_phone: 'Texting', other_activities: 'Other activities'},
    camNote: 'Caution: on sessions it never saw, this model does worse than guessing the most common class, because in the public data each class was photographed in its own sessions and the scene gives the class away. The tab shows the on-device part (loading, preprocessing, int8 inference, latency), not a reliable detector. The data set has no drowsiness class.',
    camErr: 'Could not open the camera: ', truth: 'label',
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

  function camera(p, D) {
    var K = D.camera, base = root.getAttribute('data-base');
    p.appendChild(el('p', {}, T.camIntro + fmt(K.size_int8_mb, 1) + T.camIntro2));
    var btn = el('button', {type: 'button', class: 'flt-btn'}, T.loadModel); p.appendChild(btn);
    var box = el('div', {class: 'flt-cam', style: 'display:none'}); p.appendChild(box);
    p.appendChild(el('p', {class: 'flt-note'}, T.camNote));
    var session = null, stream = null, timer = null;
    var cv = document.createElement('canvas'); cv.width = 224; cv.height = 224;
    var ctx = cv.getContext('2d', {willReadFrequently: true});
    function loadScript(src) { return new Promise(function (ok, bad) { var s = el('script', {src: src}); s.onload = ok; s.onerror = bad; document.head.appendChild(s); }); }
    btn.addEventListener('click', function () {
      btn.disabled = true; btn.textContent = T.loading;
      (window.ort ? Promise.resolve() : loadScript(ORT_URL + 'ort.min.js')).then(function () {
        ort.env.wasm.wasmPaths = ORT_URL; ort.env.wasm.numThreads = 1;
        return ort.InferenceSession.create(base + 'driver_int8.onnx?v=1', {executionProviders: ['wasm']});
      }).then(function (s) { session = s; btn.style.display = 'none'; box.style.display = 'block'; ui(); })
        .catch(function (e) { btn.textContent = String(e); });
    });
    function toTensor(src, w, h) {
      var side = Math.min(w, h) * 224 / 256;
      ctx.drawImage(src, (w - side) / 2, (h - side) / 2, side, side, 0, 0, 224, 224);
      var px = ctx.getImageData(0, 0, 224, 224).data, out = new Float32Array(3 * 224 * 224);
      var mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
      for (var i = 0; i < 224 * 224; i++) for (var c = 0; c < 3; c++) out[c * 224 * 224 + i] = (px[4 * i + c] / 255 - mean[c]) / std[c];
      return new ort.Tensor('float32', out, [1, 3, 224, 224]);
    }
    var bars, lat, img, video, camBtn;
    function ui() {
      var row = el('div', {class: 'flt-thumbs'}); box.appendChild(el('div', {class: 'flt-card-l'}, T.examples)); box.appendChild(row);
      var view = el('div', {class: 'flt-view'}); box.appendChild(view);
      img = el('img', {alt: '', width: 224, height: 224}); video = el('video', {playsinline: '', muted: '', width: 224, height: 224, style: 'display:none'});
      view.appendChild(img); view.appendChild(video);
      var right = el('div', {class: 'flt-probs'}); view.appendChild(right);
      bars = {}; K.classes.forEach(function (c) { var r = el('div', {class: 'flt-prob'}); r.appendChild(el('span', {}, T.cls[c])); var b = el('i'); r.appendChild(b); var v = el('b'); r.appendChild(v); right.appendChild(r); bars[c] = {i: b, v: v, r: r}; });
      lat = el('div', {class: 'flt-card-s'}); right.appendChild(lat);
      K.examples.forEach(function (e, i) {
        var t = el('img', {src: base + e.file + '?v=1', alt: T.cls[e.label], title: T.truth + ': ' + T.cls[e.label], width: 72, height: 72});
        t.addEventListener('click', function () { stopCam(); img.style.display = ''; video.style.display = 'none'; img.src = t.src; img.onload = function () { run(img, 224, 224); }; });
        row.appendChild(t); if (i === 0) { img.src = t.src; img.onload = function () { run(img, 224, 224); }; }
      });
      camBtn = el('button', {type: 'button', class: 'flt-btn'}, T.webcam); box.appendChild(camBtn);
      camBtn.addEventListener('click', function () { if (stream) { stopCam(); return; } startCam(); });
    }
    function run(src, w, h) {
      var x = toTensor(src, w, h), t0 = performance.now();
      return session.run({input: x}).then(function (o) {
        var ms = performance.now() - t0, z = Array.from(o.logits.data), m = Math.max.apply(null, z);
        var e = z.map(function (v) { return Math.exp(v - m); }), s = e.reduce(function (a, b) { return a + b; }, 0);
        var top = 0; e.forEach(function (v, i) { if (v > e[top]) top = i; });
        K.classes.forEach(function (c, i) { var pr = e[i] / s; bars[c].i.style.width = (100 * pr).toFixed(1) + '%'; bars[c].v.textContent = fmt(100 * pr, 0) + '%'; bars[c].r.classList.toggle('top', i === top); });
        lat.textContent = T.latency + ': ' + fmt(ms, 0) + ' ' + T.ms;
      });
    }
    function startCam() {
      navigator.mediaDevices.getUserMedia({video: {facingMode: 'user', width: 640, height: 480}, audio: false}).then(function (s) {
        stream = s; video.srcObject = s; video.play(); img.style.display = 'none'; video.style.display = ''; camBtn.textContent = T.stop;
        var busy = false;
        timer = setInterval(function () { if (busy || !video.videoWidth) return; busy = true; run(video, video.videoWidth, video.videoHeight).then(function () { busy = false; }); }, 400);
      }).catch(function (e) { lat.textContent = T.camErr + e.name; });
    }
    function stopCam() { if (timer) clearInterval(timer); timer = null; if (stream) stream.getTracks().forEach(function (t) { t.stop(); }); stream = null; if (camBtn) camBtn.textContent = T.webcam; }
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
