'use strict';
const $ = id => document.getElementById(id);
const escapeHTML = value => String(value ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const fmt = (v, digits=2) => v == null || !Number.isFinite(Number(v)) ? '—' : Number(v).toLocaleString('es-EC', {maximumFractionDigits:digits, minimumFractionDigits:digits});
const pct = v => v == null ? '—' : `${fmt(v * 100, 1)}%`;
const num = v => fmt(v, 0);
const labels = {live:'En vivo',completed:'Completado',interrupted:'Interrumpido',error:'Error',stale:'Sin señal reciente',archive:'Registro guardado',starting:'Iniciando',waiting_clients:'Esperando clientes',collecting:'Entrenamiento local',aggregating:'Agregando y evaluando',evaluating:'Evaluando modelo inicial',saving:'Guardando modelo',connected:'Conectado',training:'Entrenando',updated:'Actualización recibida',missed:'Sin respuesta',offline:'Desconectado',rejected:'Rechazado',not_connected:'Sin conexión registrada',archived:'Registro guardado',unknown:'Sin reportar',mixed:'Mixta',iid:'IID','non-iid':'non-IID'};
const label = key => labels[key] || key || '—';
const state = {runs:[], id:null, followLive:true, run:null, page:'overview', metric:'test_acc', distributions:null, compareData:null, connected:false};
const reducedMotion=window.matchMedia('(prefers-reduced-motion: reduce)');
state.motionEnabled=!reducedMotion.matches;
const iconPaths={network:'M12 8v8M5 5l7 3 7-3M5 19l7-3 7 3M5 5v14M19 5v14M3 3h4v4H3zM17 3h4v4h-4zM10 10h4v4h-4zM3 17h4v4H3zM17 17h4v4h-4z',grid:'M3 3h7v7H3zM14 3h7v7h-7zM3 14h7v7H3zM14 14h7v7h-7z',chart:'M3 3v18h18M6 15l5-5 4 3 6-8',clients:'M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2M16 3a4 4 0 0 1 0 8M22 21v-2a4 4 0 0 0-3-3.87M13 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0',layers:'M12 3l10 6-10 6L2 9zM2 13l10 6 10-6M2 17l10 6 10-6',compare:'M4 7h16M16 3l4 4-4 4M20 17H4M8 13l-4 4 4 4',database:'M20 6c0 2-4 3-8 3S4 8 4 6s4-3 8-3 8 1 8 3zM4 6v12c0 2 4 3 8 3s8-1 8-3V6M4 12c0 2 4 3 8 3s8-1 8-3',settings:'M4 7h16M4 17h16M8 4v6M16 14v6',target:'M21 12a9 9 0 1 1-3-6M12 12l8-8M15 4h5v5M16 12a4 4 0 1 1-4-4',clock:'M12 8v4l3 2M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0',expand:'M8 3H3v5M16 3h5v5M21 16v5h-5M8 21H3v-5',motion:'M5 4v16l15-8z',upload:'M12 17V3M7 8l5-5 5 5M4 17v4h16v-4',download:'M12 3v14M7 12l5 5 5-5M4 17v4h16v-4'};
const icon=name=>`<svg class="ui-icon" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${iconPaths[name]||iconPaths.network}"/></svg>`;
function setHTML(id,html){const element=$(id);if(element._html!==html){element.innerHTML=html;element._html=html;}}
function sparkline(rows,key,color){
  const values=rows.slice(-24).map(r=>r[key]);
  if(values.length<2||values.some(v=>!Number.isFinite(v)))return '';
  const low=Math.min(...values),range=Math.max(...values)-low||1;
  const points=values.map((v,i)=>`${i/(values.length-1)*84+1},${30-(v-low)/range*26}`).join(' ');
  return `<svg class="kpi-spark" viewBox="0 0 86 34" aria-hidden="true"><polyline points="${points}" fill="none" stroke="${color}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
}
Object.assign(labels,{distributing:'Distribuyendo modelo',connecting:'Conectando al servidor',retrying:'Reintentando conexión',waiting_round:'Conectado · esperando ronda',ready:'Datos y modelo listos',data_present:'Archivos preparados presentes',metadata_only:'Solo metadatos · faltan muestras',external_data:'Datos externos · sin integrar'});
Object.assign(labels,{selecting_aggregator:'Midiendo y eligiendo agregador',delegating:'Cliente agregando',round_pause:'Pausa entre rondas',aggregated:'Agregó esta ronda',centralized:'CenFL · servidor fijo',delegated:'Cliente elegido · relay central',round_robin:'Round-Robin',lottery:'Lotería uniforme',adaptive:'Adaptativa',fedavg:'Media ponderada (FedAvg)',median:'Mediana por coordenada',trimmed_mean:'Media recortada',geometric_median:'Mediana geom\u00e9trica'});
labels.evaluating='Evaluando modelo';
labels.traditional='Aprendizaje tradicional';
labels.supervised='Supervisado';
const pages = {overview:'Vista general',clients:'Clientes federados',training:'Entrenamiento',aggregation:'Agregación y elecciones',compare:'IID vs non-IID',data:'Distribución de datos',settings:'Configuración'};
const blank = text => `<div class="blank">${escapeHTML(text)}</div>`;
const fact = (name, value) => `<div class="fact"><span>${escapeHTML(name)}</span><strong>${escapeHTML(value ?? '—')}</strong></div>`;
const kpi = (name, value, note, accent=false, compact=false, spark='') => `<article class="kpi ${accent?'accent':''} ${compact?'compact':''}"><div class="kpi-top">${escapeHTML(name)}<span>${icon(/Accuracy|accuracy/.test(name)?'target':/Loss/.test(name)?'chart':/Cliente/.test(name)?'clients':'layers')}</span></div><strong>${escapeHTML(value)}</strong><small>${escapeHTML(note)}</small>${spark}</article>`;

async function api(path, timeout=8000) {
  const response = await fetch(path, {cache:'no-store', signal:AbortSignal.timeout(timeout)});
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  return response.json();
}

function setOptions(select, options, desired) {
  const signature = JSON.stringify(options);
  if (select.dataset.options !== signature) {
    select.innerHTML = options.map(o => `<option value="${escapeHTML(o.value)}">${escapeHTML(o.text)}</option>`).join('');
    select.dataset.options = signature;
  }
  if (desired != null && options.some(o=>o.value===desired)) select.value=desired;
}

function showPage(page) {
  const previousPage=state.page;
  state.page = pages[page] ? page : 'overview';
  document.body.classList.toggle('focus-mode',!!state.presentationEnabled&&state.page==='overview');
  document.querySelectorAll('nav button').forEach(b => {
    b.classList.toggle('active', b.dataset.page === state.page);
    if (b.dataset.page === state.page) b.setAttribute('aria-current','page'); else b.removeAttribute('aria-current');
  });
  $('page-title').textContent = pages[state.page];
  document.querySelectorAll('.page').forEach(p => p.classList.toggle('hidden', p.id !== `page-${state.page}` || (!state.run && !['data','compare'].includes(state.page))));
  $('empty').classList.toggle('hidden', !!state.run || ['data','compare'].includes(state.page));
  if(previousPage!==state.page)window.scrollTo(0,0);
  $('console-panel').classList.toggle('hidden',!['overview','clients'].includes(state.page));
  $('dataset-inventory-panel').classList.toggle('hidden',state.page!=='data');
  if (state.run) renderRun();
  if (state.page === 'compare' && previousPage !== 'compare') renderComparison().catch(connectionError);
  if (state.page === 'data') loadDistributions().catch(connectionError);
}

function chart(target, series, key, percent=false, title=percent?'Accuracy':'Loss') {
  const element = $(target);
  const values = s => s.rows.filter(r=>Number.isFinite(r[key]) && Number.isFinite(r.round));
  const all = series.flatMap(values);
  const W=Math.max(280,element.clientWidth||760),H=element.clientHeight||275,L=55,R=22,T=18,B=38, width=W-L-R,height=H-T-B;
  const live = state.connected && state.run?.status==='live' && target!=='compare-chart';
  const signature=JSON.stringify([W,H,key,percent,series,live,state.run?.id]);
  if(element._chartSignature===signature)return;
  element._chartSignature=signature;
  const cursor = element._chartCursor;
  const latestRound = all.length ? Math.max(...all.map(r=>r.round)) : null;
  const nextPoint = live && cursor?.run===state.run?.id && cursor?.key===key && latestRound!=null && (cursor?.round==null || latestRound>cursor.round);
  element._chartCursor = {run:state.run?.id,key,round:latestRound};
  element.dataset.latestRound=latestRound??'';
  if (!all.length) {
    element.innerHTML=blank('Sin valores registrados para esta métrica.');
    return;
  }
  const maxRound=Math.max(1,...all.map(r=>r.round));
  const maxY=percent?1:Math.max(.01,...all.map(r=>r[key]))*1.12;
  const x=r=>L+r/maxRound*width, y=v=>T+height-v/maxY*height;
  const grid=Array.from({length:5},(_,i)=>{const value=maxY*i/4;return `<line x1="${L}" x2="${W-R}" y1="${y(value)}" y2="${y(value)}" stroke="#1c314a" stroke-dasharray="3 5"/><text x="${L-12}" y="${y(value)+4}" text-anchor="end">${percent?Math.round(value*100)+'%':value.toFixed(2)}</text>`;}).join('');
  const divisions=Math.min(6,maxRound,Math.max(2,Math.floor(W/90)));
  const ticks=[...new Set(Array.from({length:divisions+1},(_,i)=>Math.round(i*maxRound/divisions)))];
  const unit = target!=='compare-chart' && state.run?.architecture==='traditional' ? 'Época' : 'Ronda';
  let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${escapeHTML(title)} por ${unit.toLowerCase()}"><title>${escapeHTML(title)} por ${unit.toLowerCase()}; los puntos incluyen su valor.</title>${grid}${ticks.map(t=>`<text x="${x(t)}" y="${H-13}" text-anchor="middle">${t}</text>`).join('')}<text x="${W-R}" y="${H-1}" text-anchor="end">${unit}</text>`;
  for (const s of series) {
    const rows=values(s);
    let previous=null;
    const path=rows.map(r=>{const command=previous!==null && r.round===previous+1?'L':'M';previous=r.round;return `${command}${x(r.round).toFixed(2)},${y(r[key]).toFixed(2)}`;}).join(' ');
    if(series.length===1&&rows.length>1&&rows.every((r,i)=>!i||r.round===rows[i-1].round+1))svg+=`<path class="chart-area" d="${path} L${x(rows.at(-1).round)},${T+height} L${x(rows[0].round)},${T+height} Z" fill="${s.color}"/>`;
    svg+=`<path class="line" d="${path}" stroke="${s.color}"/>`;
    svg+=rows.map(r=>`<circle cx="${x(r.round)}" cy="${y(r[key])}" r="3.6" fill="${s.color}" stroke="#0c1b2e" stroke-width="1.7"><title>${escapeHTML(s.name)} · ${unit} ${r.round}: ${escapeHTML(percent?pct(r[key]):fmt(r[key],4))}</title></circle>`).join('');
    const last=rows.at(-1);
    if(last && live) {
      const prior = rows.at(-2);
      if(nextPoint && prior && prior.round===last.round-1) {
        svg+=`<path class="trace-new-segment" pathLength="1" d="M${x(prior.round)},${y(prior[key])} L${x(last.round)},${y(last[key])}" stroke="${s.color}"/>`;
      }
      svg+=`<circle class="chart-current ${nextPoint?'new-reading':''}" cx="${x(last.round)}" cy="${y(last[key])}" r="7" fill="none" stroke="${s.color}"/>`;
    }
  }
  $(target).innerHTML=svg+'</svg>';
}

function renderTraining(run) {
  const traditional = run.architecture==='traditional';
  const rows = run.metrics;
  const latest = rows.at(-1);
  const unit = traditional ? 'Época' : 'Ronda';
  const mode = state.connected ? label(run.status) : 'Sin conexión';
  $('training-signal').textContent = latest ? `${mode} · ${unit} ${latest.round} evaluada${run.status==='live' ? ' · '+label(run.live.phase) : ''}` : `${mode} · Esperando evaluación inicial`;
  document.querySelectorAll('[data-federated-chart]').forEach(node=>{node.hidden=traditional;});
  const series = (field, name, color) => ({name,color,rows:rows.map(row=>({round:row.round,value:row[field]}))});
  const compare = (id, title, fields, percent=false) => chart(id,fields.map(field=>series(...field)), 'value',percent,title);
  compare('accuracy-chart','Accuracy y F1 macro',[['test_acc','Accuracy','#77acff'],['test_f1_macro','F1 macro','#48cfcc']],true);
  $('f1-coverage').textContent = rows.some(row=>Number.isFinite(row.test_f1_macro)) ? 'Test del coordinador' : 'F1 macro sin registro';
  compare('loss-chart','Pérdida en test',[['test_loss','Loss','#48cfcc']]);
  const timings = [['wall_s',`${unit} completa (s)`,'#77acff']];
  if (!traditional) timings.push(['aggregation_seconds','Cálculo del agregado (s)','#48cfcc']);
  compare('timing-chart','Duración en segundos',timings);
  setHTML('timing-legend',traditional?'<i></i> Época completa':'<i></i> Ronda completa <i class="cyan"></i> Cálculo del agregado');
  if (!traditional) {
    compare('traffic-chart','Tráfico de aplicación en MiB',[['sent_mib','Enviado','#77acff'],['received_mib','Recibido','#48cfcc']]);
    compare('efficiency-chart','Aportes válidos por MiB',[['updates_per_mib','Aportes / MiB','#62e4cb']]);
    const ratio = run.communication?.updates_per_mib;
    $('efficiency-total').textContent=ratio==null?'—':`${fmt(ratio)} AV/MiB`;
  }
}

function clientCard(c, detailed=false) {
  const m=c.metrics || {};
  const good=['connected','training','updated','aggregating','aggregated'].includes(c.status), bad=['offline','rejected'].includes(c.status);
  return `<article class="node-card"><div class="node-top"><div class="node-title"><span class="node-avatar">${escapeHTML(c.id.slice(-2).toUpperCase())}</span>Cliente ${escapeHTML(c.id)}</div><span class="node-status ${good?'good':bad?'bad':['missed','stale','not_connected'].includes(c.status)?'warning':''}">${escapeHTML(label(c.status))}</span></div><div class="node-metrics"><div><small>Accuracy local</small><strong>${pct(m.local_acc)}</strong></div><div><small>Muestras locales</small><strong>${num(c.n_train)}</strong></div>${detailed?`<div><small>Loss local</small><strong>${fmt(m.local_loss,4)}</strong></div><div><small>Entrenamiento</small><strong>${m.train_seconds==null?'—':fmt(m.train_seconds,1)+' s'}</strong></div><div><small>Norma actualización</small><strong>${fmt(m.update_norm,3)}</strong></div><div><small>Rondas sin aporte</small><strong>${num(c.misses)}</strong></div>`:''}</div><div class="node-foot">${escapeHTML(label(c.partition))} · ${escapeHTML(c.architecture||'Arquitectura sin reportar')}${detailed && c.address?' · '+escapeHTML(c.address):''}${m.round!=null?' · Último registro: ronda '+escapeHTML(m.round):''}</div></article>`;
}

function renderRoundInspector(r,round,replay,live,election) {
  const traditional=r.architecture==='traditional';
  const metrics=r.metrics.find(m=>m.round===round), total=r.config.rounds||r.live.total_rounds||0;
  const completed=r.metrics.at(-1)?.round||0, progress=total?Math.min(1,completed/total):0;
  const phase=live?r.live.phase:null, events=(r.live.phase_history||[]).filter(e=>e.round===round);
  const seen=p=>events.some(e=>e.phase===p);
  const signal=$('topology-signal');
  signal.textContent=live?'EN VIVO · '+label(phase).toUpperCase():replay?'REVISIÓN · RONDA '+round:r.status==='stale'?'SEÑAL DESACTUALIZADA':'REGISTRO · '+label(r.status).toUpperCase();
  signal.className='stage-signal'+(live?' is-live':['stale','error','interrupted'].includes(r.status)?' is-warning':'');
  document.querySelector('.round-inspector').classList.toggle('is-live',live);
  const unit=traditional?'Época':'Ronda';
  setHTML('round-progress',`<div class="round-heading"><svg class="round-orbit" viewBox="0 0 60 60" role="img" aria-label="${Math.round(progress*100)}% completado"><circle class="orbit-track" cx="30" cy="30" r="25"/><circle class="orbit-value" cx="30" cy="30" r="25" stroke-dasharray="157.08" stroke-dashoffset="${157.08*(1-progress)}"/><text x="30" y="34" text-anchor="middle">${Math.round(progress*100)}%</text></svg><div><strong>${unit} ${round??'—'}<span class="muted"> / ${total||'—'}</span></strong><small>${replay?'Consulta histórica':live?'Experimento en curso':label(r.status)}<br>${completed} ${unit.toLowerCase()}s completadas</small></div></div>`);
  const contributed=r.clients.some(c=>(c.history||[]).some(h=>h.round===round&&h.status==='ok'));
  const steps=traditional ? [['Entrenar en el servidor','collecting',round>0&&metrics?.test_acc!=null],['Evaluar modelo','evaluating',metrics?.test_acc!=null]] : [
    ['Distribuir modelo','distributing',seen('distributing')||contributed],
    ['Entrenar localmente','collecting',seen('collecting')||contributed],
    ...(r.architecture==='delegated'?[['Elegir agregador','selecting_aggregator',!!election]]:[]),
    ['Agregar aportes',r.architecture==='delegated'?'delegating':'aggregating',election?.status==='completed'||metrics?.updates_ok>0],
    ['Evaluar modelo','evaluating',metrics?.test_acc!=null]
  ];
  setHTML('phase-pipeline',steps.map(([title,key,observed],i)=>{
    const active=live&&phase===key;
    return `<div class="pipeline-step ${active?'is-active':observed?'is-done':''}"><span class="step-dot">${active?'●':observed?'✓':String(i+1).padStart(2,'0')}</span><div><strong>${title}</strong><small>${active?'En proceso':observed?'Registrado':'Sin registro aún'}</small></div></div>`;
  }).join(''));
  setHTML('phase-trail',events.length?events.slice(-3).reverse().map(e=>`<div class="phase-trail-item"><span>${escapeHTML(label(e.phase))}</span><time>${new Date(e.at*1000).toLocaleTimeString('es-EC',{hour12:false})}</time></div>`).join(''):'<p class="phase-trail-empty">Sin trazas de fase para esta ronda.</p>');
  const sent=r.metrics.at(-1)?.bytes_sent_total,received=r.metrics.at(-1)?.bytes_received_total;
  const stats=[['clients','NODOS REGISTRADOS',num(r.clients.length)],['layers','APORTES · ESTA RONDA',metrics?.updates_ok!=null?num(metrics.updates_ok):num(r.clients.filter(c=>c.round===round&&['updated','aggregating','aggregated'].includes(c.status)).length)],['upload','ENVIADO · ACUMULADO',sent==null?'Sin medición':fmt(sent/1024,1)+' KiB'],['download','RECIBIDO · ACUMULADO',received==null?'Sin medición':fmt(received/1024,1)+' KiB']];
  setHTML('network-telemetry',stats.map(([symbol,title,value])=>`<div class="network-stat"><span>${icon(symbol)}${title}</span><strong>${escapeHTML(value)}</strong></div>`).join(''));
}

// The topology uses recorded observations only; round playback never invents traffic.
function renderTopology(r) {
  if(state.topologyRun!==r.id){state.topologyRun=r.id;state.topologyRound='latest';}
  const history=r.aggregation_history||[], metrics=r.metrics||[];
  const rounds=[...new Set([...metrics.map(m=>m.round),...history.map(e=>e.round)])].filter(Number.isFinite).sort((a,b)=>a-b);
  setOptions($('topology-round'),[{value:'latest',text:r.status==='live'?'Ahora · en vivo':'Última observación'},...rounds.map(n=>({value:String(n),text:`Ronda ${n}`}))],state.topologyRound);
  const replay=state.topologyRound!=='latest';
  const live=!replay && r.status==='live' && state.connected;
  const phase=r.live.phase;
  const recent=p=>live && (phase===p || (r.live.phase_history||[]).some(e=>e.phase===p && e.round===r.live.round && Date.now()/1000-e.at>=0 && Date.now()/1000-e.at<3));
  $('experiment-topology').classList.toggle('motion-paused',!live||!state.motionEnabled||reducedMotion.matches);
  const round=replay?Number(state.topologyRound):(r.status==='live'?r.live.round:rounds.at(-1));
  const attempts=history.filter(e=>e.round===round), election=attempts.at(-1);
  const traditional=r.architecture==='traditional';
  const delegated=r.architecture==='delegated', supported=['centralized','delegated','traditional'].includes(r.architecture||'centralized');
  const selected=delegated?election?.selected:'server';
  renderRoundInspector(r,round,replay,live,election);
  const aggregation=r.config.aggregation||{}, experiment=r.config.experiment||{};
  const tags=[r.dataset||'Dataset sin reportar',label(r.architecture||'centralized'),traditional?'Pool privado completo':label(r.partition),experiment.alpha!=null?`α = ${experiment.alpha}`:null,`${r.model||'Modelo sin reportar'} · ${label(r.strategy)}`,traditional?null:label(aggregation.method||election?.method||'fedavg'),traditional?null:delegated?label(aggregation.policy||election?.policy):'Agregador fijo',r.config.seed!=null?`Semilla ${r.config.seed}`:null].filter(Boolean);
  $('topology-tags').innerHTML=tags.map(t=>`<span class="small-badge">${escapeHTML(t)}</span>`).join('');
  if(!supported){$('experiment-topology').innerHTML=blank(`Arquitectura ${r.architecture}: métricas disponibles; todavía no hay un mapa de enlaces registrado para este modo.`);$('experiment-topology')._graphHTML=null;$('topology-caption').textContent='No se infieren enlaces de red de una arquitectura desconocida.';return;}
  const clients=r.clients, H=Math.max(350,clients.length*76+50), cy=H/2, marker='topology-arrow';
  const edge=(d,color,dashed=false,active=false)=>`<path class="${active?'flow-active':''}" d="${d}" fill="none" stroke="${color}" opacity="${active?1:.5}" stroke-width="${active?2:1.3}" ${dashed||active?'stroke-dasharray="5 6"':''} marker-end="url(#${marker})"/>${active&&state.motionEnabled&&!reducedMotion.matches?`<circle class="flow-particle" r="3" fill="${color}" filter="url(#particle-glow)"><animateMotion dur="1.8s" repeatCount="indefinite" path="${d}"/></circle>`:''}`;
  const box=(x,y,w,title,detail,color,tooltip='',symbol='network')=>`<g class="graph-node"><title>${escapeHTML(tooltip||title+' · '+detail)}</title><rect x="${x}" y="${y-27}" width="${w}" height="54" rx="9" fill="url(#node-fill)" stroke="${color}"/><rect x="${x+10}" y="${y-16}" width="29" height="32" rx="6" fill="${color}" opacity=".1"/><g transform="translate(${x+16} ${y-9}) scale(.7)" fill="none" stroke="${color}" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round"><path d="${iconPaths[symbol]||iconPaths.network}"/></g><text x="${x+48}" y="${y-3}">${escapeHTML(title.length>19?title.slice(0,18)+"\u2026":title)}</text><text class="graph-small" x="${x+48}" y="${y+14}">${escapeHTML(detail.length>26?detail.slice(0,25)+"\u2026":detail)}</text><circle cx="${x+w-12}" cy="${y-15}" r="2.4" fill="${color}"/></g>`;
  let nodes='',edges='';
  clients.forEach((c,i)=>{
    const y=42+i*76, recorded=(c.history||[]).filter(m=>Number(m.round)===round).at(-1);
    const contributed=recorded?.status==='ok'||election?.contributors?.includes(c.id);
    const status=replay?(recorded?(recorded.status==='ok'?'Aporte validado':recorded.status):'Sin registro'):label(c.status);
    const failed=(recorded&&recorded.status!=='ok')||(!replay&&['offline','rejected','missed'].includes(c.status));
    const color=failed?'#f4b95f':contributed?'#48cfcc':replay||c.status==='not_connected'?'#60758b':'#77acff';
    const available=!['offline','rejected','not_connected','missed'].includes(c.status);
    const uploaded=live && c.status==='updated' && c.round===round && Date.now()/1000-c.event_at<3;
    const probed = delegated && available && contributed && recent('selecting_aggregator');
    edges+=edge(`M215 ${y} C270 ${y} 270 ${cy-8} 325 ${cy-8}`,probed?'#aa9bff':color,!contributed,uploaded||probed);
    edges+=edge(`M325 ${cy+10} C270 ${cy+10} 270 ${y+24} 215 ${y+24}`,probed?'#aa9bff':'#77acff',true,available&&(recent('distributing')||probed));
    const training=live && phase==='collecting' && c.status==='training';
    nodes+=`<g class="${training?'node-training':''}">${box(15,y,200,`Cliente ${c.id.slice(0,16)}`,status,color,`Cliente ${c.id} · ${status} · ${c.n_train??'Sin reporte de'} muestras · ${label(c.partition)}`,'clients')}</g>`;
  });
  edges+=edge(`M515 ${cy-8} L615 ${cy-8}`,'#48cfcc',delegated&&!election,delegated?recent('delegating')&&!!selected:recent('evaluating')||recent('aggregating'));
  if(delegated)edges+=edge(`M710 ${cy+28} L710 ${cy+85} L420 ${cy+85} L420 ${cy+29}`,'#48cfcc',true,live&&election?.status==='completed'&&Date.now()/1000-(election.completed_at||0)<3);
  nodes+=`<g class="${live&&['aggregating','evaluating','selecting_aggregator'].includes(phase)?'node-training':''}">${box(325,cy,190,'Coordinador',live?label(phase):delegated?'Relay + evaluación':'Agrega + evalúa','#77acff')}</g>`;
  nodes+=`<g class="${live&&phase==='delegating'?'node-training':''}">`+box(615,cy,190,delegated?(selected?`Agregador ${selected}`:'Agregador por elegir'):'Modelo global',delegated?(election?.status==='failed'?'Intento fallido':election?.status==='completed'?'Cálculo completado':'Esperando elección'):'Evaluación en test',election?.status==='failed'?'#f4b95f':'#48cfcc')+'</g>';
  if(r.strategy==='logits'){
    edges+=edge(`M615 ${cy+123} L515 ${cy+28}`,'#77acff',true);
    nodes+=box(615,cy+123,190,'Datos públicos','Consenso + destilación','#77acff','Ejemplos públicos compartidos para alinear probabilidades; los datos privados permanecen locales.');
  }
  if (traditional) {
    nodes = box(15,cy,200,'Pool privado','Datos reunidos','#77acff','','database');
    nodes += `<g class="${live&&phase==='collecting'?'node-training':''}">${box(325,cy,190,'Servidor',live?label(phase):'Entrenamiento local','#77acff')}</g>`;
    nodes += box(615,cy,190,'Modelo supervisado','Evaluación en test','#48cfcc','','target');
    edges = edge(`M215 ${cy} L325 ${cy}`,'#77acff',false,recent('collecting'));
    edges += edge(`M515 ${cy} L615 ${cy}`,'#48cfcc',false,recent('evaluating'));
  }
  const graphHTML=`<svg class="experiment-graph" viewBox="0 0 830 ${H}" role="img" aria-label="Grafo del entrenamiento ${escapeHTML(r.dataset)} ronda ${round??'pendiente'}"><defs><marker id="${marker}" markerWidth="7" markerHeight="7" refX="6" refY="3.5" orient="auto-start-reverse"><path d="M0 0 L7 3.5 L0 7" fill="context-stroke"/></marker><linearGradient id="node-fill" x2="0" y2="1"><stop stop-color="#1a2d43"/><stop offset="1" stop-color="#112034"/></linearGradient><filter id="particle-glow" x="-200%" y="-200%" width="500%" height="500%"><feGaussianBlur stdDeviation="2"/><feMerge><feMergeNode/><feMergeNode in="SourceGraphic"/></feMerge></filter></defs><circle cx="420" cy="${cy}" r="67" fill="none" stroke="#2e5264" stroke-dasharray="2 7" opacity=".4"/><circle cx="420" cy="${cy}" r="92" fill="none" stroke="#294252" opacity=".2"/>${edges}${nodes}<text class="graph-label" x="263" y="20" text-anchor="middle">${traditional?'DATOS LOCALES':'APORTES →'}</text><text class="graph-small" x="563" y="${cy-24}" text-anchor="middle">${traditional?'Evaluaci\u00f3n':delegated?'Actualizaciones':'Modelo'}</text>${!traditional&&!clients.length?'<text x="30" y="100">Esperando clientes registrados</text>':''}</svg>`;
  if($('experiment-topology')._graphHTML!==graphHTML){$('experiment-topology').innerHTML=graphHTML;$('experiment-topology')._graphHTML=graphHTML;}
  const graph=$('experiment-topology').querySelector('.experiment-graph');
  if(graph){if(live&&state.motionEnabled&&!reducedMotion.matches)graph.unpauseAnimations();else graph.pauseAnimations();}
  $('topology-caption').textContent=traditional?`Época ${round??'pendiente'} · El servidor entrena con el pool privado y evalúa con el test separado.`:`${replay?'Consulta histórica':r.status==='live'?'Observación en vivo':'Ejecución guardada'} · Ronda ${round??'pendiente'} · ${delegated?'El cliente elegido calcula; los enlaces pasan por el coordinador. No hay P2P directo.':'El servidor agrega en todas las rondas.'} ${live?'Fase: '+label(phase)+'. Flechas móviles: operación actual o registrada en los últimos 3 s. ':''}Flechas de vuelta: distribución del modelo. La animación representa operaciones observadas, no paquetes individuales.${replay?' Estados según aportes registrados en esa ronda.':''}`;
}

function renderRun() {
  const r=state.run;if(!r)return;
  const traditional=r.architecture==='traditional';
  $('election-overview').closest('.panel').classList.toggle('hidden',traditional);
  renderTopology(r);
  const latest=r.metrics.at(-1)||{}, first=r.metrics[0]||{};
  const connected=r.status==='live'?r.clients.filter(c=>!['offline','rejected','not_connected'].includes(c.status)).length:null;
  const expected=r.config.expected_clients ?? r.live.expected_clients ?? r.clients.length;
  const completed=latest.round||0,total=r.config.rounds||r.live.total_rounds||0;
  const phase=r.status==='live'?r.live.phase:r.status;
  $('experiment-title').textContent=({fashion_mnist:'Fashion-MNIST',kmnist:'KMNIST',mnist:'MNIST',uci_har:'UCI HAR'})[r.dataset]||r.dataset||'Experimento federado';
  $('run-subtitle').textContent=`${r.dataset||'Dataset sin reportar'} · ${r.strategy.toUpperCase()} · ${label(r.partition)} · ${r.model||'Modelo sin reportar'} · ${r.id}`;
  $('run-subtitle').title=$('run-subtitle').textContent;
  $('run-status').textContent=label(r.status).toUpperCase();
  $('run-status').className='badge '+(r.status==='live'?'live':r.status==='stale'?'warn':'');
  $('client-count').textContent=r.clients.length;
  const diff=latest.test_acc!=null && first.test_acc!=null?(latest.test_acc-first.test_acc)*100:null;
  const finalCard=traditional?kpi('F1 macro',fmt(latest.test_f1_macro,3),'Promedio por clase en test'):kpi(r.status==='live'?'Clientes conectados':'Clientes registrados',`${num(connected??r.clients.length)} / ${num(expected)}`,r.status==='live'?'Conexiones observadas por el servidor':'Consulta histórica; sin conexión en vivo');
  setHTML('kpis',kpi('Accuracy global',pct(latest.test_acc),diff==null?'Esperando evaluación':`${diff>=0?'+':''}${fmt(diff,1)} pp desde la evaluación inicial`,true,false,sparkline(r.metrics,'test_acc','#62e4cb'))+kpi('Loss de test',fmt(latest.test_loss,4),'Evaluación en el conjunto de test',false,false,sparkline(r.metrics,'test_loss','#85adff'))+kpi(traditional?'Épocas completadas':'Rondas completadas',`${num(completed)} / ${num(total)}`,r.status==='live'?`Ahora: ${label(phase).toLowerCase()}`:label(r.status))+finalCard);
  const metricTitle = {test_acc:'Accuracy',test_loss:'Loss',test_f1_macro:'F1 macro'}[state.metric];
  chart('main-chart',[{rows:r.metrics,color:'#77acff',name:metricTitle}],state.metric,state.metric!=='test_loss',metricTitle);
  $('chart-caption').textContent=`${metricTitle} de test · ${r.metrics.filter(row=>Number.isFinite(row[state.metric])).length} evaluaciones registradas`;
  renderTraining(r);
  const elapsed=r.status==='live' && r.live.round_started_at?Date.now()/1000-r.live.round_started_at:null;
  $('coordinator').innerHTML=`<div class="phase">${escapeHTML(label(phase))}</div><p class="muted">${escapeHTML(traditional?'Entrenamiento supervisado sobre el pool privado.':r.strategy==='fedavg'?'Combinaci?n de deltas del modelo.':'Consenso de probabilidades y destilación.')}</p><div class="progress-label"><span>Progreso del experimento</span><strong>${total?Math.round(completed/total*100):0}%</strong></div><div class="progress"><div style="width:${total?Math.min(100,completed/total*100):0}%"></div></div><div class="facts">${fact('Modelo',r.model)}${fact('Parámetros',num(r.model_params))}${fact('Cifrado',r.config.encryption_enabled?'Fernet activo':'Desactivado')}${fact('Ronda actual',r.status==='live'?num(r.live.round):num(completed))}${fact(elapsed==null?'Muestras públicas':'Tiempo de ronda',elapsed==null?num(r.public_samples):fmt(Math.max(0,elapsed),0)+' s')}</div>`;
  $('overview-clients').innerHTML=r.clients.map(c=>clientCard(c)).join('')||blank('Esperando la primera conexión.');
  if(latest.bytes_sent_total!=null) {
    $('coordinator').insertAdjacentHTML('beforeend',`<div class="facts">${fact('Enviado · acumulado',fmt(latest.bytes_sent_total/1024,1)+' KiB')}${fact('Recibido · acumulado',fmt(latest.bytes_received_total/1024,1)+' KiB')}</div><p class="muted footnote">Tramas de aplicación, con cifrado si está activo. No incluye cabeceras TCP/IP.</p>`);
  }
  $('client-details').innerHTML=r.clients.map(c=>clientCard(c,true)).join('')||blank('Aún no hay clientes registrados.');
  $('events').innerHTML=r.events.slice(-14).reverse().map(line=>{
    const parts=line.split(' | ');const time=parts.shift();return `<div class="event ${/WARNING|ERROR|OFFLINE/.test(line)?'warning':''}"><small>${escapeHTML(time)}</small>${escapeHTML(parts.join(' · ')||line)}</div>`;
  }).join('')||blank('Los eventos aparecerán cuando el servidor esté en marcha.');
  const roundNumbers=[...new Set(r.clients.flatMap(c=>c.history.map(h=>h.round)))].sort((a,b)=>a-b);
  $('participation').innerHTML=roundNumbers.length?`<table><thead><tr><th>Cliente</th>${roundNumbers.map(n=>`<th>R${n}</th>`).join('')}</tr></thead><tbody>${r.clients.map(c=>`<tr><td>${escapeHTML(c.id)}</td>${roundNumbers.map(n=>{const row=c.history.find(h=>h.round===n);const status=row?.status||'none';return `<td><span class="cell ${escapeHTML(status)}" title="${escapeHTML(c.id)} · ronda ${n}: ${escapeHTML(status)}">${status==='ok'?'✓':status==='none'?'·':'!'}</span></td>`;}).join('')}</tr>`).join('')}</tbody></table>`:blank('Sin rondas registradas.');
  setHTML('rounds-table',r.metrics.length?`<table><thead><tr><th>${traditional?'Época':'Ronda'}</th><th>Accuracy</th><th>F1 macro</th><th>Loss</th><th>Duración</th>${traditional?'':'<th>Actualizaciones</th><th>Clientes activos</th><th>AV/MiB</th><th>Norma agregada</th>'}</tr></thead><tbody>${r.metrics.slice().reverse().map(m=>`<tr><td>${num(m.round)}${m.round===0?' · Inicial':''}</td><td>${pct(m.test_acc)}</td><td>${fmt(m.test_f1_macro,3)}</td><td>${fmt(m.test_loss,4)}</td><td>${fmt(m.wall_s,2)} s</td>${traditional?'':`<td>${num(m.updates_ok)}</td><td>${num(m.clients_alive)}</td><td>${fmt(m.updates_per_mib)}</td><td>${fmt(m.agg_norm,3)}</td>`}</tr>`).join('')}</tbody></table>`:blank('Esperando la evaluación inicial.'));
  const t=r.config.training||{};
  $('config').innerHTML=[['Estrategia',r.strategy.toUpperCase()],['Partición reportada',label(r.partition)],['Modelo',r.model],['Rondas',num(total)],['Épocas locales',t.local_epochs],['Batch size',t.batch_size],['Learning rate',t.lr],['Optimizador',t.optimizer],['Timeout por ronda',r.config.round_timeout_s==null?null:r.config.round_timeout_s+' s'],['Privacidad diferencial',r.config.dp?.enabled?'Habilitada':'Desactivada'],['Inicio registrado',r.started_at],['Conjunto de test',r.config.test_file],['Directorio de resultados','runs/'+r.id]].map(([a,b])=>fact(a,b)).join('');
  $('artifacts').innerHTML=r.artifacts.map(a=>`<div class="artifact">${['metrics.csv','client_metrics.csv','summary.json','metrics.png'].includes(a.name)?`<a href="/api/download?id=${encodeURIComponent(r.id)}&file=${encodeURIComponent(a.name)}">${escapeHTML(a.name)}</a>`:`<strong>${escapeHTML(a.name)}</strong>`}<span>${fmt(a.bytes/1024,1)} KB</span></div>`).join('')||blank('Los artefactos aparecerán al registrar resultados.');
  renderAggregation(r);
}

function renderElectionActivity(r) {
  const history = r.aggregation_history || [];
  const last = history.at(-1);
  $('election-activity').hidden = r.architecture!=='delegated' || !last;
  if ($('election-activity').hidden) return;
  const live = r.status==='live' && state.connected;
  const statuses = {completed:'Completado',failed:'Fallido',selected:'Agregando'};
  setHTML('election-timeline',history.slice(-8).reverse().map((e,index)=>{
    const status=Object.hasOwn(statuses,e.status)?e.status:'selected';
    return `<li class="election-event ${status} ${live&&index===0?'new-election':''}"><span>R${num(e.round)} · intento ${num(e.attempt)}</span><strong>${escapeHTML(e.selected)}</strong><small>${statuses[status]}</small></li>`;
  }).join(''));
  const scores = Object.entries(last.scores||{}).filter(([,value])=>Number.isFinite(value));
  setHTML('candidate-bars',scores.map(([id,score])=>`<div class="candidate-bar ${id===last.selected?'chosen':''} ${live?'live-score':''}"><span>${escapeHTML(id)}</span><div class="score-track" role="meter" aria-label="Score de ${escapeHTML(id)}" aria-valuemin="0" aria-valuemax="1" aria-valuenow="${score}"><div style="width:${Math.max(0,Math.min(100,100*score))}%"></div></div><strong>${fmt(score,4)}</strong></div>`).join(''));
}

function renderAggregation(r) {
  renderElectionActivity(r);
  if (r.architecture==='traditional') {
    $('aggregation-title').textContent='Entrenamiento tradicional';
    $('aggregation-description').textContent='El modelo se actualiza directamente en el servidor con los datos reunidos.';
    $('aggregation-mode').textContent=label(r.architecture);
    $('candidate-panel').classList.add('hidden');
    $('aggregation-kpis').innerHTML='';
    $('aggregation-flow').innerHTML=blank('El flujo del entrenamiento se observa en Vista general.');
    $('aggregation-scope').textContent='';
    $('aggregation-history-title').textContent='Épocas registradas';
    $('election-table').innerHTML=blank('Consulta Entrenamiento para ver los valores por época.');
    return;
  }
  const history=r.aggregation_history||[], last=history.at(-1);
  const delegated=r.architecture==='delegated';
  const completed=history.filter(e=>e.status==='completed');
  const aggregation=r.config.aggregation||{};
  const selected=last?.selected||(delegated?'Por elegir':'server');
  const policy=delegated?label(aggregation.policy||last?.policy||'adaptive'):'Servidor fijo';
  const method=label(aggregation.method||last?.method||'fedavg');
  const coordinatorDescription=$('coordinator').querySelector('p.muted');
  if(coordinatorDescription)coordinatorDescription.textContent=`${r.strategy==='fedavg'?'Deltas de pesos':'Probabilidades públicas'} · ${method}`;
  const changes=completed.slice(1).filter((e,i)=>e.selected!==completed[i].selected).length;
  const centralRounds=r.metrics.filter(m=>m.round>0 && m.updates_ok>0);
  $('aggregation-title').textContent=delegated?'Un cliente distinto puede agregar cada ronda':'El servidor agrega en cada ronda';
  $('aggregation-description').textContent=delegated?'El historial distingue una elección de un cálculo completado.':'CenFL: los clientes entrenan localmente y el servidor construye y evalúa el modelo global.';
  $('candidate-panel').classList.toggle('hidden',!delegated);
  $('aggregation-history-title').textContent=delegated?'Elecciones, cambios y resultados':'Agregaciones completadas en el servidor';
  $('aggregation-mode').textContent=label(r.architecture||'centralized');
  $('election-overview').innerHTML=`<div class="election-summary"><div><strong>${escapeHTML(selected==='server'?'Servidor central':selected==='Por elegir'?selected:'Cliente '+selected)}</strong><p class="muted">${escapeHTML(policy)} · ${escapeHTML(method)}${last?' · Ronda '+last.round:''}</p></div><span class="badge ${last?.status==='completed'?'live':last?.status==='failed'?'warn':''}">${escapeHTML(last?last.status==='completed'?'Cálculo completado':last.status==='failed'?'Intento fallido':'Elección registrada':delegated?'Esperando actualizaciones':'Agregación central')}</span></div><p class="muted footnote">${delegated?'El cliente elegido calcula la agregación. El coordinador sigue transportando las actualizaciones y evaluando el modelo.':'El servidor calcula la agregación; esta ejecución no cambia el rol entre clientes.'}</p>`;
  $('aggregation-kpis').innerHTML=kpi('Último agregador',selected==='server'?'Servidor':selected,last?'Ronda '+last.round:'Todavía sin elección',true)+kpi('Cálculos completados',num(completed.length),delegated?'Confirmados por respuesta del cliente':'Esta ejecución utiliza el servidor')+kpi('Cambios de cliente',num(changes),'Entre agregaciones completadas')+kpi('Intentos fallidos',num(history.filter(e=>e.status==='failed').length),'Sin reemplazo silencioso por el servidor');
  if(!delegated)$('aggregation-kpis').innerHTML=kpi('Agregador fijo','Servidor','CenFL · sin elección de clientes',true)+kpi('Rondas agregadas',num(centralRounds.length),'Con al menos una actualización válida')+kpi('Método',method,'Calculado en el coordinador',false,true)+kpi('Último cálculo',centralRounds.length?fmt(centralRounds.at(-1).aggregation_seconds*1000,2)+' ms':'—','Tiempo de agregación; excluye evaluación');
  const clients=r.clients, H=Math.max(290,clients.length*68+50), center=H/2;
  const nodes=clients.map((c,i)=>{
    const y=35+i*(H-70)/Math.max(1,clients.length-1);
    return `<path d="M166 ${y} L235 ${y} L292 ${center}" stroke="#335879" fill="none" marker-end="url(#flow-arrow)"/><rect x="20" y="${y-22}" width="146" height="44" rx="8" fill="${c.id===selected?'#113c3d':'#142b46'}" stroke="${c.id===selected?'#48cfcc':'#335879'}"/><text x="93" y="${y+5}" text-anchor="middle">Cliente ${escapeHTML(c.id.slice(0,14))}</text>`;
  }).join('');
  $('aggregation-flow').innerHTML=`<svg class="aggregation-graph" viewBox="0 0 760 ${H}" role="img" aria-label="Clientes envían actualizaciones al coordinador, que las reenvía al agregador elegido y recibe el resultado"><defs><marker id="flow-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0 0 L8 4 L0 8" fill="#6594c2"/></marker></defs>${nodes}<rect x="295" y="${center-45}" width="174" height="90" rx="12" fill="#152e4e" stroke="#77acff"/><text x="382" y="${center-5}" text-anchor="middle">Coordinador</text><text class="graph-small" x="382" y="${center+20}" text-anchor="middle">${delegated?'Relay + evaluación':'Agregación + evaluación'}</text>${delegated?`<path d="M470 ${center-12} L576 ${center-12}" fill="none" stroke="#48cfcc" stroke-width="2" marker-end="url(#flow-arrow)"/><text class="graph-small" x="522" y="${center-26}" text-anchor="middle">Actualizaciones</text><rect x="580" y="${center-45}" width="160" height="90" rx="12" fill="#113c3d" stroke="#48cfcc"/><text x="660" y="${center-5}" text-anchor="middle">${escapeHTML(selected.slice(0,18))}</text><text class="graph-small" x="660" y="${center+20}" text-anchor="middle">Rol de agregador</text><path d="M580 ${center+45} L580 ${center+80} L382 ${center+80} L382 ${center+48}" fill="none" stroke="#48cfcc" stroke-dasharray="5 4" marker-end="url(#flow-arrow)"/><text class="graph-small" x="485" y="${center+102}" text-anchor="middle">Resultado agregado</text>`:''}</svg>`;
  $('aggregation-scope').textContent=delegated?'Primera etapa: cálculo distribuido con transporte central. No hay enlaces directos P2P entre clientes. Los datos de entrenamiento no se transmiten; el agregador recibe deltas o probabilidades individuales.':'CenFL: el servidor mantiene el rol de agregador en todas las rondas.';
  if(!delegated) {
    const graph=$('aggregation-flow').querySelector('svg');
    graph.setAttribute('aria-label','CenFL: los clientes envían actualizaciones; el servidor agrega y evalúa el modelo global.');
    graph.insertAdjacentHTML('beforeend',`<path d="M470 ${center} L575 ${center}" fill="none" stroke="#77acff" stroke-width="2" marker-end="url(#flow-arrow)"/><rect x="580" y="${center-45}" width="160" height="90" rx="12" fill="#142b46" stroke="#77acff"/><text x="660" y="${center-5}" text-anchor="middle">Modelo global</text><text class="graph-small" x="660" y="${center+20}" text-anchor="middle">Evaluado en test</text>`);
  }
  const reason={highest_resource_score:'Mayor puntuación de recursos',next_active_registered_client:'Siguiente cliente activo en el orden registrado',uniform_seeded_draw:'Sorteo uniforme entre candidatos activos'};
  const scoreLabels = {cpu_free:'CPU libre', ram_free:'RAM libre', network:'Respuesta', reliability:'Fiabilidad', fairness:'Equidad'};
  const scoreDetail = document.getElementById('score-breakdown');
  const terms = last?.score_terms?.[last.selected];
  scoreDetail.hidden = !terms;
  if (terms) {
    scoreDetail.innerHTML = `<strong>Score de ${escapeHTML(last.selected)}: ${fmt(last.scores[last.selected],4)}</strong><div class="score-terms">${Object.entries(scoreLabels).map(([key,title])=>`<div><span>${title}</span><strong>${fmt(terms[key],4)}</strong></div>`).join('')}</div>`;
  }
  $('candidate-table').innerHTML=last?`<p class="muted">${escapeHTML(reason[last.reason]||last.reason)} · ${escapeHTML(label(last.policy))}</p><table><thead><tr><th>Cliente</th><th>CPU usada</th><th>RAM usada</th><th>RTT</th><th>Fiabilidad</th><th>Elegido antes</th><th>Score</th><th>Elección</th></tr></thead><tbody>${(last.candidates||[]).map(c=>`<tr><td>${escapeHTML(c.id)}</td><td>${c.cpu==null?'—':fmt(c.cpu,1)+'%'}</td><td>${c.ram==null?'—':fmt(c.ram,1)+'%'}</td><td>${fmt(c.latency_ms,2)} ms</td><td>${pct(c.reliability)}</td><td>${num(c.selections_before)}</td><td>${fmt(last.scores?.[c.id],4)}</td><td>${c.id===last.selected?'Elegido':'—'}</td></tr>`).join('')}</tbody></table>`:blank(delegated?'Los candidatos aparecerán después de recibir las actualizaciones de la primera ronda.':'No hay elecciones de clientes en una ejecución centralizada.');
  $('election-table').innerHTML=history.length?`<table><thead><tr><th>Ronda</th><th>Intento</th><th>Agregador</th><th>Política</th><th>Método</th><th>Resultado</th><th>Cálculo</th><th>Contribuyentes</th></tr></thead><tbody>${history.slice().reverse().map(e=>`<tr><td>${e.round}</td><td>${e.attempt}</td><td>${escapeHTML(e.selected)}</td><td>${escapeHTML(label(e.policy))}</td><td>${escapeHTML(label(e.method))}</td><td title="${escapeHTML(e.error||'')}">${e.status==='completed'?'Completado':e.status==='failed'?'Fallido':'Pendiente'}</td><td>${e.aggregation_seconds==null?'—':fmt(e.aggregation_seconds*1000,2)+' ms'}</td><td>${escapeHTML(e.contributors?.join(', ')||'—')}</td></tr>`).join('')}</tbody></table>`:blank('Sin elecciones registradas.');
  if(!delegated)$('election-table').innerHTML=centralRounds.length?`<table><thead><tr><th>Ronda</th><th>Agregador</th><th>Método</th><th>Actualizaciones</th><th>Cálculo</th><th>Accuracy</th></tr></thead><tbody>${centralRounds.slice().reverse().map(m=>`<tr><td>${num(m.round)}</td><td>Servidor</td><td>${escapeHTML(label(m.aggregation_method||'fedavg'))}</td><td>${num(m.updates_ok)}</td><td>${fmt(m.aggregation_seconds*1000,2)} ms</td><td>${pct(m.test_acc)}</td></tr>`).join('')}</tbody></table>`:blank('Esperando la primera agregación del servidor.');
}

function connectionError(error) {
  state.connected=false;
  $('experiment-topology').classList.add('motion-paused');
  $('experiment-topology').querySelector('.experiment-graph')?.pauseAnimations();
  $('topology-signal').className='stage-signal is-warning';
  $('topology-signal').textContent='CONEXIÓN INTERRUMPIDA';
  document.querySelector('.round-inspector').classList.remove('is-live');
  document.querySelectorAll('.pipeline-step.is-active').forEach(e=>e.classList.remove('is-active'));
  $('election-timeline').querySelector('.new-election')?.classList.remove('new-election');
  document.querySelectorAll('.live-score,.new-reading,.trace-new-segment').forEach(e=>{
    e.classList.remove('live-score','new-reading','trace-new-segment');
  });
  if(state.run)renderTraining(state.run);
  $('connection').textContent='Sin conexión';$('connection').className='badge warn';
  $('notice').className='notice error';
  $('notice').textContent='No se pudo actualizar el monitor. Los valores visibles son la última lectura; se reintentará automáticamente.';
  console.warn('Monitor:',error.message);
}

async function refresh() {
  try {
    const [catalog,live]=await Promise.all([api('/api/runs',20000),api('/api/live')]);state.runs=catalog.runs;
    renderConsole(live);
    if(state.followLive)state.id=state.runs.find(r=>r.status==='live')?.id||(state.runs.some(r=>r.id===state.id)?state.id:null);
    else if(!state.runs.some(r=>r.id===state.id)){state.followLive=true;state.id=null;}
    const options=state.runs.map(r=>({value:r.id,text:`${r.dataset||'Sin dataset'} · ${label(r.architecture||'centralized')} · ${r.id} · ${label(r.partition)} · ${label(r.status)}`}));
    setOptions($('run-select'),[{value:'__live__',text:'En vivo · esperar servidor'},...options],state.followLive?'__live__':state.id);
    const wanted=state.id;
    const run=wanted?await api('/api/run?id='+encodeURIComponent(wanted)):null;
    if(wanted!==state.id)return;
    state.run=run;state.connected=true;
    $('connection').className='badge live';$('connection').textContent='Monitor conectado';
    $('notice').className='notice';
    $('notice').textContent=run?(run.status==='live'?'Actualización automática cada 1,5 s · Datos reales del coordinador y sus clientes.':run.status==='stale'?'El coordinador dejó de enviar señal. Se conservan sus últimos registros, pero no se confirma que siga activo.':'Consulta de una ejecución guardada · Sus métricas no representan conexiones actuales.'):'Esperando servidor local. Los clientes iniciados por consola aparecen abajo, incluso si están reintentando conectarse. Puedes seleccionar una ejecución histórica en el menú.';
    $('last-update').textContent='Última lectura: '+new Date().toLocaleTimeString('es-EC')+' · Solo lectura';
    showPage(state.page);
    const previousA=$('compare-a').value, previousB=$('compare-b').value;
    setOptions($('compare-a'),options,previousA||state.runs.find(r=>r.partition==='iid')?.id||options[0]?.value);
    setOptions($('compare-b'),options,previousB||state.runs.find(r=>r.partition==='non-iid')?.id||options[1]?.value||options[0]?.value);
    if(state.page==='compare')await renderComparison();
  } catch(error) {connectionError(error);}
}

function renderConsole(payload) {
  const clients=payload.clients||[];
  const active=clients.filter(c=>c.active).length;
  if(!state.run)$('client-count').textContent=active;
  $('console-count').textContent=active?`${active} ACTIVOS`:'ESPERANDO';
  const ids=[...new Set([...(payload.expected_ids||[]),...clients.map(c=>c.client_id)])];
  $('console-clients').innerHTML=ids.map(id=>{
    const matches=clients.filter(c=>c.client_id===id);
    if(!matches.length)return `<article class="node-card"><div class="node-top"><strong>Cliente ${escapeHTML(id)}</strong><span class="node-status">Esperando proceso</span></div><p class="muted">Sin proceso local observado.</p></article>`;
    return matches.map(c=>`<article class="node-card"><div class="node-top"><strong>Cliente ${escapeHTML(c.client_id)}</strong><span class="node-status ${c.active?'good':''}">${escapeHTML(label(c.status))}</span></div><div class="facts">${fact('Dataset',c.dataset)}${fact('Partición',label(c.partition))}${fact('Destino',`${c.server_host}:${c.server_port}`)}${fact('Muestras',num(c.n_train))}${fact('Proceso',c.pid)}${fact('Ronda',num(c.round))}</div>${c.reason?`<p class="muted footnote">${escapeHTML(c.reason)}</p>`:''}</article>`).join('');
  }).join('')||blank('Esperando clientes iniciados con python -m client.client.');
}

async function renderComparison() {
  const a=$('compare-a').value,b=$('compare-b').value;
  if(!a||!b){$('compare-warning').textContent='Necesitas dos ejecuciones para comparar IID y non-IID.';$('compare-chart').innerHTML=blank('Todavía no hay dos ejecuciones disponibles.');$('compare-summary').innerHTML='';return;}
  const [ra,rb]=await Promise.all([api('/api/run?id='+encodeURIComponent(a)),api('/api/run?id='+encodeURIComponent(b))]);
  if(a!==$('compare-a').value||b!==$('compare-b').value)return;
  state.compareData=[ra,rb];
  const warnings=[];
  if(ra.architecture!==rb.architecture)warnings.push('Difiere la arquitectura de coordinación.');
  if(JSON.stringify(ra.config.aggregation)!==JSON.stringify(rb.config.aggregation))warnings.push('Difieren método o política de agregación.');
  if(ra.dataset!==rb.dataset)warnings.push('Son datasets distintos: esta comparación no aísla el efecto IID/non-IID.');
  if(a===b)warnings.push('Selecciona dos ejecuciones distintas.');
  if(![ra.partition,rb.partition].includes('iid')||![ra.partition,rb.partition].includes('non-iid'))warnings.push('No hay un par etiquetado IID / non-IID; revisa las particiones reportadas.');
  for(const [name,va,vb] of [['estrategia',ra.strategy,rb.strategy],['modelo',JSON.stringify(ra.config.model),JSON.stringify(rb.config.model)],['privacidad diferencial',JSON.stringify(ra.config.dp),JSON.stringify(rb.config.dp)],['entrenamiento',JSON.stringify(ra.config.training),JSON.stringify(rb.config.training)],['conjunto de test',ra.config.test_file,rb.config.test_file],['rondas planificadas',ra.config.rounds,rb.config.rounds],['clientes esperados',JSON.stringify(ra.config.expected_client_ids),JSON.stringify(rb.config.expected_client_ids)],['semilla',ra.config.seed,rb.config.seed],['pool de entrenamiento',ra.config.experiment?.pool_sha256,rb.config.experiment?.pool_sha256]]) {
    if(va!==vb)warnings.push(`Difiere ${name}.`);
  }
  if(['live','stale'].includes(ra.status)||['live','stale'].includes(rb.status))warnings.push('Alguna ejecución está en curso o no tiene cierre confirmado.');
  $('compare-warning').textContent=warnings.length?warnings.join(' '):'Configuración registrada compatible. Para un experimento controlado, verifica también datos, semillas y asignación de clientes.';
  const ma=new Map(ra.metrics.map(r=>[r.round,r]));
  const common=rb.metrics.filter(r=>ma.has(r.round)&&r.test_acc!=null&&ma.get(r.round).test_acc!=null).sort((x,y)=>x.round-y.round);
  const last=common.at(-1),accA=last?ma.get(last.round).test_acc:null,accB=last?.test_acc;
  $('compare-summary').innerHTML=kpi('A · '+label(ra.partition),pct(accA),'Accuracy en la última ronda común',true)+kpi('B · '+label(rb.partition),pct(accB),'Accuracy en la última ronda común')+kpi('Diferencia A − B',last?fmt((accA-accB)*100,1)+' pp':'—','No implica significancia estadística')+kpi('Ronda común',last?num(last.round):'—','Comparación con el mismo presupuesto de rondas');
  chart('compare-chart',[{rows:ra.metrics,color:'#77acff',name:'A · '+ra.id},{rows:rb.metrics,color:'#48cfcc',name:'B · '+rb.id}],'test_acc',true);
}

async function loadDistributions() {
  if(!state.distributions) {
    const [distributions,inventory]=await Promise.all([api('/api/distributions'),api('/api/datasets')]);
    state.distributions=distributions;
    $('dataset-inventory').innerHTML=`<table><thead><tr><th>Dataset</th><th>Estado</th><th>Train privado</th><th>Público</th><th>Test</th><th>Archivos</th><th>Ubicación</th></tr></thead><tbody>${inventory.datasets.map(d=>`<tr><td>${escapeHTML(d.name)}</td><td>${escapeHTML(label(d.status))}</td><td>${num(d.train)}</td><td>${num(d.public)}</td><td>${num(d.test)}</td><td>${num(d.files)}</td><td>${escapeHTML(d.path)}</td></tr>`).join('')}</tbody></table>`;
    setOptions($('dataset'),[{value:'run',text:'Ejecución seleccionada'},{value:'legacy',text:'Fashion-MNIST · IID / non-IID original'},...Object.entries(distributions.datasets).map(([id,d])=>({value:id,text:`${d.display_name||id} · IID / Dirichlet`}))],$('dataset').value);
  }
  renderDistributions();
}

function renderDistributions() {
  if(!state.distributions)return;
  const dataset=$('dataset').value;
  const data=dataset==='run'?state.run?.config.experiment:dataset==='legacy'?state.distributions.legacy:state.distributions.datasets[dataset];
  const options=[];
  if(dataset==='run')options.push({value:'run',text:data?label(data.partition):'Sin metadatos de muestras'});
  if(dataset==='legacy') {
    for(const key of ['iid','noniid'])if(data?.[key])options.push({value:key,text:key==='iid'?'IID · Mezcla uniforme':'non-IID · Orden por etiquetas'});
  }
  if(!['legacy','run'].includes(dataset)) {
    for(const seed of Object.keys(data?.iid||{}))options.push({value:seed+'|iid',text:seed+' · IID'});
    for(const [seed,alphas] of Object.entries(data?.dirichlet||{}))for(const alpha of Object.keys(alphas))options.push({value:seed+'|'+alpha,text:seed+' · '+alpha});
  }
  const previous=$('partition').value;
  setOptions($('partition'),options,options.some(o=>o.value===previous)?previous:options[0]?.value);
  let clients,summary;
  if(dataset==='run')clients=data?.distributions;
  else if(dataset==='legacy')clients=data?.[$('partition').value];
  else {const [seed,alpha]=$('partition').value.split('|');const partition=alpha==='iid'?data?.iid?.[seed]:data?.dirichlet?.[seed]?.[alpha];clients=partition?.clients;summary=partition?.summary;}
  if(!clients||!Object.keys(clients).length){$('distribution').innerHTML=blank('No hay metadatos de preparación para esta selección.');$('distribution-note').textContent='';return;}
  clients=Object.fromEntries(Object.entries(clients).map(([id,c])=>[id,c.counts?c:{counts:c,total:Object.values(c).reduce((a,b)=>a+b,0)}]));
  const classes=[...new Set(Object.values(clients).flatMap(c=>Object.keys(c.counts||{})))].sort((a,b)=>Number(a)-Number(b));
  const names=data.class_names||['T-shirt/top','Trouser','Pullover','Dress','Coat','Sandal','Shirt','Sneaker','Bag','Ankle boot'];
  const maximum=Math.max(1,...Object.values(clients).flatMap(c=>Object.values(c.counts||{})));
  $('distribution').innerHTML=`<table class="heat"><thead><tr><th>Cliente</th>${classes.map(c=>`<th>${escapeHTML(names[Number(c)]||c)}</th>`).join('')}<th>Total</th></tr></thead><tbody>${Object.entries(clients).map(([id,c])=>`<tr><td>${escapeHTML(id)}</td>${classes.map(k=>{const n=c.counts?.[k]||0;return `<td style="background:rgba(92,159,244,${(.04+n/maximum*.45).toFixed(3)})">${num(n)}</td>`;}).join('')}<td>${num(c.total??Object.values(c.counts||{}).reduce((a,b)=>a+b,0))}</td></tr>`).join('')}</tbody></table>`;
  $('distribution-note').textContent=dataset==='run'?`Muestras reales asignadas por dashboard_experiment.py · Semilla ${data.seed} · ${state.run.id}`:summary?`Entropía normalizada media: ${fmt(summary.mean_entropy_norm,3)} · Divergencia JS media: ${fmt(summary.mean_js_divergence,3)}. Alpha pequeño suele producir más heterogeneidad; no se etiqueta automáticamente como non-IID en una ejecución.`:'Fuente: data/processed/distributions.json. Estas particiones originales no se deben atribuir a ejecuciones smoke o Dirichlet.';
}

document.querySelectorAll('[data-page]').forEach(b=>b.addEventListener('click',()=>{location.hash=b.dataset.page;}));
document.querySelectorAll('[data-goto]').forEach(b=>b.addEventListener('click',()=>{location.hash=b.dataset.goto;}));
window.addEventListener('hashchange',()=>showPage(location.hash.slice(1)));
window.addEventListener('resize',()=>{
  if(state.run)renderRun();
  if(state.page==='compare' && state.compareData) {
    const [ra,rb]=state.compareData;
    chart('compare-chart',[{rows:ra.metrics,color:'#77acff',name:'A · '+ra.id},{rows:rb.metrics,color:'#48cfcc',name:'B · '+rb.id}],'test_acc',true);
  }
});
document.querySelectorAll('[data-metric]').forEach(b=>b.addEventListener('click',()=>{state.metric=b.dataset.metric;document.querySelectorAll('[data-metric]').forEach(x=>x.classList.toggle('active',x===b));renderRun();}));
$('run-select').addEventListener('change',()=>{state.followLive=$('run-select').value==='__live__';state.id=state.followLive?null:$('run-select').value;requestRefresh();});
$('refresh').addEventListener('click',requestRefresh);
$('download').addEventListener('click',()=>{if(state.id)location.href='/api/download?id='+encodeURIComponent(state.id)+'&file=metrics.csv';});
$('topology-round').addEventListener('change',event=>{state.topologyRound=event.target.value;if(state.run)renderTopology(state.run);});
for(const id of ['compare-a','compare-b'])$(id).addEventListener('change',()=>renderComparison().catch(connectionError));
for(const id of ['dataset','partition'])$(id).addEventListener('change',renderDistributions);
let refreshing=false;
async function requestRefresh(){if(refreshing)return;refreshing=true;$('refresh').classList.add('is-refreshing');try{await refresh();}finally{refreshing=false;$('refresh').classList.remove('is-refreshing');}}
async function poll(){await requestRefresh();setTimeout(poll,1500);}
function updateMotion(){
  const enabled=state.motionEnabled&&!reducedMotion.matches;
  document.body.classList.toggle('motion-disabled',!enabled);
  $('motion-toggle').setAttribute('aria-pressed',String(enabled));
  $('motion-toggle').innerHTML=icon('motion')+(enabled?'Movimiento activado':'Movimiento desactivado');
  $('motion-toggle').title=reducedMotion.matches?'Tu sistema tiene activada la preferencia de movimiento reducido.':'Activar o desactivar las animaciones del monitor';
  if(state.run)renderTopology(state.run);
}
function setPresentation(enabled){
  state.presentationEnabled=enabled;
  document.body.classList.toggle('focus-mode',enabled&&state.page==='overview');
  $('presentation-toggle').setAttribute('aria-pressed',String(enabled));
  $('presentation-toggle').innerHTML=icon('expand')+(enabled?'Salir de presentación':'Modo presentación');
  requestAnimationFrame(()=>{if(state.run)renderRun();});
}
$('motion-toggle').addEventListener('click',()=>{state.motionEnabled=!state.motionEnabled;updateMotion();});
reducedMotion.addEventListener('change',updateMotion);
$('presentation-toggle').addEventListener('click',()=>setPresentation(!state.presentationEnabled));
window.addEventListener('keydown',event=>{if(event.key==='Escape'&&state.presentationEnabled)setPresentation(false);});
const navIcons={overview:'grid',clients:'clients',training:'chart',aggregation:'layers',compare:'compare',data:'database',settings:'settings'};
document.querySelectorAll('nav [data-page]').forEach(button=>{button.querySelector('span').innerHTML=icon(navIcons[button.dataset.page]);});
document.querySelector('.brand-icon').innerHTML=icon('network');
$('presentation-toggle').innerHTML=icon('expand')+'Modo presentación';
updateMotion();
showPage(location.hash.slice(1));poll();
