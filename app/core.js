/* Calculations of the case-study app, ported from fleet/savings.py, fleet/experiment.py and
   fleet/scania.py. tests/test_js_port.py runs this file under Node and compares every function with
   the Python original. The site loads the same file as assets/case16/core.js. */
(function (root) {
  "use strict";
  var BEHAVIOURS = ["harsh_brake_per_100km", "harsh_accel_per_100km", "idle_share", "overspeed_share"];
  var COST = [[0, 7, 8, 9, 10], [200, 0, 7, 8, 9], [300, 200, 0, 7, 8], [400, 300, 200, 0, 7], [500, 400, 300, 200, 0]];

  function predictedL100(base, effects, reference, profile) {
    var rel = 0;
    BEHAVIOURS.forEach(function (b) { rel += effects[b] * (profile[b] - reference[b]); });
    return base * Math.max(0.5, 1 + rel);
  }
  function monthlyCost(l100, trucks, km, price) { return trucks * km * l100 / 100 * price; }
  function scenario(base, effects, reference, current, target, trucks, km, price) {
    var now = predictedL100(base, effects, reference, current), nw = predictedL100(base, effects, reference, target);
    var cNow = monthlyCost(now, trucks, km, price), cNew = monthlyCost(nw, trucks, km, price);
    return { l100_now: now, l100_target: nw, cost_now: cNow, cost_target: cNew, saving_month: cNow - cNew,
             saving_pct: cNow ? (cNow - cNew) / cNow : 0 };
  }

  // standard normal: erfc after W. J. Cody's rational approximations (relative error < 1e-14)
  function erfc(x) {
    var z = Math.abs(x), t, r;
    if (z < 0.5) { return 1 - erfSmall(x); }
    if (z < 4) {
      var p = [3.004592610201616005e2, 4.519189537118729422e2, 3.393208167343436870e2, 1.529892850469404039e2,
               4.316222722205673530e1, 7.211758250883093659, 5.641955174789739711e-1, -1.368648573827167067e-7];
      var q = [3.004592609569832933e2, 7.909509253278980272e2, 9.313540948506096211e2, 6.389802644656311665e2,
               2.775854447439876434e2, 7.700015293522947295e1, 1.278272731962942351e1, 1];
      var num = p[7], den = q[7];
      for (var i = 6; i >= 0; i--) { num = num * z + p[i]; den = den * z + q[i]; }
      r = Math.exp(-z * z) * num / den;
    } else {
      var pp = [-2.99610707703542174e-3, -4.94730910623250734e-2, -2.26956593539686930e-1, -2.78661308609647788e-1,
                -2.23192459734184686e-2];
      var qq = [1.06209230528467918e-2, 1.91308926107829841e-1, 1.05167510706793207, 1.98733201817135256, 1];
      var zi = 1 / (z * z), n2 = pp[4], d2 = qq[4];
      for (var j = 3; j >= 0; j--) { n2 = n2 * zi + pp[j]; d2 = d2 * zi + qq[j]; }
      t = (0.5641895835477563 + zi * n2 / d2) / z;
      r = Math.exp(-z * z) * t;
    }
    return x < 0 ? 2 - r : r;
  }
  function erfSmall(x) {
    var a = [3.16112374387056560, 1.13864154151050156e2, 3.77485237685302021e2, 3.20937758913846947e3,
             1.85777706184603153e-1];
    var b = [2.36012909523441209e1, 2.44024637934444173e2, 1.28261652607737228e3, 2.84423683343917062e3];
    var z = x * x, num = a[4] * z, den = z;
    for (var i = 0; i < 3; i++) { num = (num + a[i]) * z; den = (den + b[i]) * z; }
    return x * (num + a[3]) / (den + b[3]);
  }
  function normCdf(x) { return 0.5 * erfc(-x / Math.SQRT2); }
  // inverse: Acklam's approximation refined by one Halley step
  function normInv(p) {
    var a = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.383577518672690e2, -3.066479806614716e1, 2.506628277459239];
    var b = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    var c = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    var d = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    var q, r, x;
    if (p < 0.02425) {
      q = Math.sqrt(-2 * Math.log(p));
      x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else if (p > 1 - 0.02425) {
      q = Math.sqrt(-2 * Math.log(1 - p));
      x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
    } else {
      q = p - 0.5; r = q * q;
      x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
    }
    var e = normCdf(x) - p, u = e * Math.sqrt(2 * Math.PI) * Math.exp(x * x / 2);
    return x - u / (1 + x * u / 2);
  }

  function branchMeanVar(cvB, cvW, icc, m, weeks) { return cvB * cvB * (icc + (1 - icc) / m) + cvW * cvW / (weeks * m); }
  function power(effect, k, m, weeks, cvB, cvW, icc, alpha) {
    alpha = alpha === undefined ? 0.05 : alpha;
    var se = Math.sqrt(2 * branchMeanVar(cvB, cvW, icc, m, weeks) / k), z = normInv(1 - alpha / 2);
    return normCdf(effect / se - z) + normCdf(-effect / se - z);
  }
  function branchesNeeded(effect, m, weeks, cvB, cvW, icc, target, alpha, maxK) {
    target = target || 0.8; maxK = maxK || 500;
    for (var k = 2; k <= maxK; k++) { if (power(effect, k, m, weeks, cvB, cvW, icc, alpha) >= target) return k; }
    return null;
  }
  function weeksNeeded(effect, k, m, cvB, cvW, icc, target, alpha, maxW) {
    target = target || 0.8; maxW = maxW || 104;
    for (var w = 1; w <= maxW; w++) { if (power(effect, k, m, w, cvB, cvW, icc, alpha) >= target) return w; }
    return null;
  }
  // cost of the alert policy from one row of the validation threshold curve (alert = class 4)
  function policyCost(row) {
    var c = 0;
    for (var k = 0; k < 5; k++) { c += row["alert_" + k] * COST[k][4] + row["quiet_" + k] * COST[k][0]; }
    return c;
  }

  // PERCLOS (fleet/eyes.py): share of closed frames in the window ending at each frame, null until full
  function perclos(closed, fps, windowS) {
    var n = Math.round(fps * windowS), out = new Array(closed.length).fill(null), cs = [0];
    for (var i = 0; i < closed.length; i++) cs.push(cs[i] + closed[i]);
    for (var j = n - 1; j < closed.length; j++) out[j] = (cs[j + 1] - cs[j + 1 - n]) / n;
    return out;
  }
  function measuredPerclos(p, tpr, fpr) { return p * tpr + (1 - p) * fpr; }
  function correctedPerclos(m, tpr, fpr) { return Math.min(1, Math.max(0, (m - fpr) / (tpr - fpr))); }

  // threshold on P(closed) that maximises the mean of the two recalls, the lowest on ties (eyes.balanced_threshold)
  function balanced(p, closed, t) {
    var h1 = 0, n1 = 0, h0 = 0, n0 = 0;
    for (var i = 0; i < p.length; i++) { if (closed[i]) { n1++; if (p[i] >= t) h1++; } else { n0++; if (p[i] < t) h0++; } }
    return (h1 / n1 + h0 / n0) / 2;
  }
  function balancedThreshold(p, closed) {
    var u = p.slice().sort(function (a, b) { return a - b; }).filter(function (v, i, a) { return i === 0 || v !== a[i - 1]; });
    var best = -1, tBest = 0.5;
    for (var i = 0; i < u.length; i++) { var b = balanced(p, closed, u[i]); if (b > best + 1e-12) { best = b; tBest = u[i]; } }
    return tBest;
  }
  function median(a) { var s = a.slice().sort(function (x, y) { return x - y; }), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; }
  // per-person threshold from a few seconds of open and of closed eyes (eyes.person_calibration)
  function personCalibration(pOpen, pClosed, minBalanced) {
    if (minBalanced == null) minBalanced = 0.75;
    if (!pOpen.length || !pClosed.length) return {threshold: null, balanced_accuracy: null, ok: false};
    var p = pOpen.concat(pClosed), closed = pOpen.map(function () { return 0; }).concat(pClosed.map(function () { return 1; }));
    var t = balancedThreshold(p, closed), below = p.filter(function (v) { return v < t; });
    var thr = below.length ? (t + Math.max.apply(null, below)) / 2 : t, bal = balanced(p, closed, thr);
    return {threshold: thr, balanced_accuracy: bal, ok: median(pClosed) > median(pOpen) && bal >= minBalanced};
  }

  var api = { BEHAVIOURS: BEHAVIOURS, COST: COST, predictedL100: predictedL100, monthlyCost: monthlyCost,
              scenario: scenario, normCdf: normCdf, normInv: normInv, power: power, branchesNeeded: branchesNeeded,
              weeksNeeded: weeksNeeded, policyCost: policyCost, perclos: perclos, measuredPerclos: measuredPerclos,
              correctedPerclos: correctedPerclos, balancedThreshold: balancedThreshold, personCalibration: personCalibration };
  if (typeof module !== "undefined" && module.exports) { module.exports = api; } else { root.FleetCore = api; }
})(this);
