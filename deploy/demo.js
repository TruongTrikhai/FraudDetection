"use strict";

// Every value shown below comes from the bundled synthetic replay or numeric controls.
const $ = id => document.getElementById(id);
const items = replay.rows;
const names = {APPROVE: "Approve", STEP_UP: "Step up", BLOCK: "Block"};
const colors = {APPROVE: "#098779", STEP_UP: "#d59020", BLOCK: "#d64a60"};
const actions = Object.keys(names);
const num = (v, d = 2) => v.toLocaleString("en-US", {minimumFractionDigits:d, maximumFractionDigits:d, roundingMode:"halfEven"});
const pct = v => num(100*v) + "%";
const money = v => "$" + num(v);
const badge = k => `<span class="badge ${k}">${names[k]}</span>`;
const line = (key, value) => `<div class="row line">${key}<strong>${value}</strong></div>`;
const track = (v, color) => `<div class="track"><b style="width:${v*100}%;background:${color}"></b></div>`;
const pair = (a,b,c,d) => `<div class="pair"><div>${a}<div class="stat">${b}</div></div><div>${c}<div class="stat">${d}</div></div></div>`;
const cm = replay.costs, su = replay.step;
const sliders = [
  ["Fixed cost of a false block (USD)", cm.false_positive_base, 0.5, 30, 0.5],
  ["False block loss as a share of amount", cm.false_positive_amount_rate*100, 0, 100, 1],
  ["Missed fraud loss as a share of amount", cm.false_negative_amount_rate*100, 0, 200, 1],
  ["Cost per verification (USD)", su.c_su, 0, 10, 0.25],
  ["Fraud stopped by verification", su.r*100, 0, 100, 1],
  ["Genuine customers who abandon verification", su.a*100, 0, 100, 1]
];
const defaults = sliders.map(s => s[1]);
let page = "feed", cursor = items.length, selected = cursor, timer = null;

function losses(row, [base, fp, fn, fee, rate, abandon]) {
  const approve = row.risk * row.amount * fn/100;
  const block = (1-row.risk) * (base + row.amount * fp/100);
  return {APPROVE: approve, STEP_UP: fee + (1-rate/100)*approve + abandon/100*block, BLOCK: block};
}
function choose(costs) {
  if (costs.STEP_UP < Math.min(costs.APPROVE, costs.BLOCK)) return "STEP_UP";
  return costs.BLOCK <= costs.APPROVE ? "BLOCK" : "APPROVE";
}
function explain(row) {
  const reasons = row.weights.map(([key,v]) =>
    line(key, "+"+num(v,3)) + track(v / row.weights[0][1], colors[row.action])).join("");
  return `<div class="row"><h2>Transaction #${selected}</h2>${badge(row.action)}</div>
    ${pair("Illustrative risk", pct(row.risk), "Amount (USD)", num(row.amount))}
    <small>Positive contributions</small>
    ${reasons || "<p>No feature raised this score.</p>"}
    <p>Weights are in log-odds. Bars are relative to the largest positive contribution for this payment.</p>`;
}
function showExplanation(row) {
  $("detail").innerHTML = explain(row);
  const total = row.weights.reduce((v,[,w]) => v+w, row.base);
  const costs = losses(row, defaults);
  $("decision").innerHTML = `<h2>From score to M4 decision</h2>
    ${line("Prior transactions for this UID in the past hour", row.prior)}
    ${line("Base value", num(row.base,3))}${line("Total log-odds", num(total,3))}
    <p>The sigmoid converts the total to an illustrative probability. The policy compares three expected costs.</p>
    ${actions.map(k => line(badge(k),money(costs[k]))).join("")}
    <p>Verification must cost less than both direct actions. A tie between approval and blocking goes to blocking.</p>`;
}
function feed(rows) {
  const grid = [0,25,50,75,100].map(n => {
    const y = 230 - n*2.1;
    return `<text x="39" y="${y+4}" text-anchor="end">${n}%</text><path stroke="#dbe5eb" d="M48,${y}H689"/>`;
  });
  const points = rows.map((r,i) => {
    const x = 51 + 634*i/Math.max(1,rows.length-1);
    return `<circle cx="${x}" cy="${230-r.risk*210}" r="3.5" fill="${colors[r.action]}" opacity=".8">
      <title>#${i+1} · ${money(r.amount)} · ${pct(r.risk)} · ${names[r.action]}</title></circle>`;
  });
  $("scatter").innerHTML = grid.join("") + points.join("") +
    `<text x="48" y="256">1</text><text x="690" text-anchor="end" y="256">${cursor}</text>`;
  $("selection").innerHTML = explain(items[selected-1]);
  const filter = $("filter").value;
  $("events").innerHTML = rows.map((r,i) => [r,i+1]).filter(([r]) => !filter || filter === r.action)
    .slice(-20).reverse().map(([r,n]) => `<tr class="${n===selected?"selected":""}">
    <td><button data-seq="${n}">#${n}</button></td><td>${num(r.amount)}</td><td>${r.prior}</td>
    <td>${pct(r.risk)}</td><td>${badge(r.action)}</td></tr>`).join("") ||
    '<tr><td colspan="5">No matching transactions.</td></tr>';
}
function scenario(rows) {
  const values = sliders.map((_,i) => +$("s"+i).value);
  values.forEach((v,i) => $("v"+i).value = [0,3].includes(i) ? money(v) : v+"%");
  const counts = {APPROVE:0,STEP_UP:0,BLOCK:0};
  let current=0, alternative=0, changes=0;
  for (const r of rows) {
    const costs = losses(r, values), action = choose(costs);
    current += costs[r.action];
    alternative += costs[action];
    counts[action]++;
    if (action !== r.action) changes++;
  }
  const row=items[selected-1], costs=losses(row,values);
  $("comparison").innerHTML = `<h2>Decisions changed · ${changes} of ${cursor}</h2>
    ${pair("Original actions",money(current),"Scenario actions",money(alternative))}
    <p>Both totals use the selected assumptions. These are expected costs. No outcomes are available.</p>
    ${actions.map(k=>line(badge(k),rows.filter(r=>r.action===k).length+" → "+counts[k])).join("")}
    <h3>Transaction #${selected} · ${badge(row.action)} → ${badge(choose(costs))}</h3>
    ${actions.map(k=>line(names[k],money(costs[k]))).join("")}`;
}
function drift(rows) {
  const current = replay.reference.map(()=>0);
  rows.forEach(r => current[Math.min(5,Math.floor(r.amount/50))]++);
  const sum = replay.reference.reduce((a,b)=>a+b,0);
  let psi=0;
  const chart = current.map((n,i) => {
    const p=replay.reference[i]/sum, q=n/rows.length, smooth=q||0.0001;
    psi += (p-smooth)*Math.log(p/smooth);
    const label=i===5 ? "$250 and above" : `$${50*i} to under $${50*(i+1)}`;
    return line(label, pct(p)+" / "+pct(q)) + track(p,"#89a4ba") + track(q,"#087a72");
  });
  $("drift").innerHTML = `<h2>Amount PSI · ${num(psi,5)} · ${psi>0.2?"Above threshold":"Within threshold"}</h2>
    <p>Reference in blue (${sum} synthetic payments) / replay in green (${cursor}). An alert fires above 0.2. Small samples can trigger alerts.</p>
    ${chart.join("")}`;
}
function render() {
  const rows = items.slice(0,cursor);
  $("state").textContent = "●  M4  ·  " + (timer?"Playing":cursor===items.length?"Complete":"Paused");
  $("seek").value=cursor;
  $("position").value=cursor+" / "+items.length;
  $("play").textContent=timer?"Pause":cursor===items.length?"Replay":"Resume";
  $("metrics").innerHTML = ["",...actions].map(k=>{
    const n=k?rows.filter(r=>r.action===k).length:cursor;
    const ratio=n/(k?cursor:items.length);
    const caption=k?pct(ratio)+" of processed":"of "+items.length+" transactions";
    return `<div class="panel"><b>${names[k]||"Processed"}</b><div class="stat">${n}</div>
      <p>${caption}</p>${track(ratio,colors[k]||"#305f91")}</div>`;
  }).join("");
  if (page==="feed") feed(rows);
  if (page==="explain") showExplanation(items[selected-1]);
  if (page==="cost") scenario(rows);
  if (page==="drift") drift(rows);
}
function stop() { clearInterval(timer); timer=null; }
function seek(n) { stop(); cursor=selected=n; render(); }
function show(view) {
  stop();
  page=view;
  document.querySelectorAll("[data-page]").forEach(btn=>{
    const active=btn.dataset.page===page;
    btn.setAttribute("aria-pressed", String(active));
    $(btn.dataset.page).hidden=!active;
  });
  $("controls").hidden=page!=="feed";
  render();
}
$("legend").innerHTML=actions.map(k=>`<span><b style="color:${colors[k]}">●</b> ${names[k]}</span>`).join("");
$("sliders").innerHTML=sliders.map(([label,v,min,max,step],i)=>`<label>
  <span class="row">${label}<output id="v${i}"></output></span>
  <input type="range" id="s${i}" min="${min}" max="${max}" step="${step}" value="${v}"></label>`).join("");
$("sliders").oninput=render;
$("reset").onclick=()=>{defaults.forEach((v,i)=>$("s"+i).value=v);render();};
$("seek").max=items.length;
$("seek").oninput=e=>seek(+e.target.value);
$("first").onclick=()=>seek(1);
$("latest").onclick=()=>seek(items.length);
$("filter").onchange=render;
$("events").onclick=e=>{
  if (e.target.dataset.seq) { selected=+e.target.dataset.seq; show("explain"); window.scrollTo(0,0); }
};
document.querySelectorAll("[data-page]").forEach(btn=>btn.onclick=()=>show(btn.dataset.page));
$("play").onclick=()=>{
  if(timer) {stop();render();return;}
  if(cursor===items.length) cursor=selected=1;
  timer=setInterval(()=>{
    cursor=selected=Math.min(items.length,cursor+Number($("speed").value)/5);
    if(cursor===items.length) stop();
    render();
  },200);
  render();
};
show("feed");
