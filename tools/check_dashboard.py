"""Browser regression checks against real saved runs, with an owned local server.

Requires optional Playwright and a browser. Run both demos before this check.
python -m tools.check_dashboard --browser-channel msedge
"""
import argparse
import json
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description="Verificación del dashboard en navegador")
    parser.add_argument("--runs",type=Path,default=ROOT/'runs')
    parser.add_argument("--browser-channel",default='msedge' if sys.platform=='win32' else None)
    parser.add_argument("--output",type=Path,default=ROOT/'private'/f'dashboard-qa-{datetime.now():%Y%m%d-%H%M%S}')
    args=parser.parse_args()
    from playwright.sync_api import sync_playwright
    args.output.mkdir(parents=True,exist_ok=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    base=f'http://127.0.0.1:{port}'
    def api(route):
        with urlopen(base+route,timeout=8) as response:return json.load(response)
    handle=(args.output/'server.log').open('wb')
    server=subprocess.Popen([sys.executable,'-m','dashboard.server','--port',str(port),'--runs',str(args.runs.resolve())],cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT)
    checks=[]
    try:
        deadline=time.monotonic()+30
        while True:
            try:catalog=api('/api/runs');break
            except OSError:
                if server.poll() is not None or time.monotonic()>deadline:raise RuntimeError('No inició el dashboard')
                time.sleep(.1)
        saved=[r for r in catalog['runs'] if r['status']=='completed']
        central=next((r for r in saved if r.get('architecture')=='centralized'),None)
        delegated=next((r for r in saved if r.get('architecture')=='delegated'),None)
        if not central or not delegated:raise RuntimeError('Ejecuta primero una demo centralizada y una delegada para validar ambos modos')
        with sync_playwright() as p:
            browser=p.chromium.launch(channel=args.browser_channel,headless=True)
            page=browser.new_page(viewport={'width':1512,'height':1000})
            errors=[]
            page.on('pageerror',lambda error:errors.append(str(error)))
            page.goto(base)
            page.get_by_text('Monitor conectado',exact=True).wait_for()
            page.locator('#run-select').select_option(central['id'])
            page.wait_for_function("(id)=>document.querySelector('#run-subtitle').textContent.includes(id)",arg=central['id'])
            assert page.locator('#kpis .kpi').count()==4
            assert page.locator('#main-chart svg').count()==1
            assert page.locator('#experiment-topology svg').count()==1
            assert page.locator('#experiment-topology .flow-active').count()==0
            assert page.locator('#experiment-topology').inner_text().count('Cliente ')==4
            page.locator('#topology-round').select_option('1')
            assert 'Consulta histórica · Ronda 1' in page.locator('#topology-caption').inner_text()
            assert page.locator('#experiment-topology .flow-active').count()==0
            assert 'Aporte validado' in page.locator('#experiment-topology').inner_text()
            page.locator('#topology-round').select_option('latest')
            assert page.locator('#phase-pipeline .pipeline-step').count()==4
            assert page.locator('#network-telemetry .network-stat').count()==4
            page.locator('#presentation-toggle').click()
            assert page.locator('body').evaluate("e=>e.classList.contains('focus-mode')")
            assert not page.locator('.sidebar').is_visible()
            page.keyboard.press('Escape')
            assert page.locator('.sidebar').is_visible()
            page.locator('#motion-toggle').click()
            assert page.locator('#motion-toggle').get_attribute('aria-pressed')=='false'
            page.locator('#motion-toggle').click()
            assert page.locator('#motion-toggle').get_attribute('aria-pressed')=='true'
            checks.append('presentation controls and motion toggle')
            page.screenshot(path=str(args.output/'topology-centralized.png'),full_page=False,animations='disabled')
            checks.append('overview topology and recorded round playback')
            page.get_by_role('button',name='Loss',exact=True).click()
            assert 'Loss de test' in page.locator('#chart-caption').inner_text()
            checks.append('overview and metric switch')
            page.get_by_role('button',name='Clientes',exact=False).click()
            page.locator('#page-clients').wait_for(state='visible')
            assert page.locator('#client-details .node-card').count()==4
            assert page.locator('#participation .cell.ok').count()>0
            checks.append('clients and participation')
            page.get_by_role('button',name='Entrenamiento',exact=False).click()
            page.locator('#page-training').wait_for(state='visible')
            assert page.locator('#rounds-table tbody tr').count()>1
            assert page.locator('#traffic-chart svg').count()==1
            assert page.locator('#efficiency-chart svg').count()==1
            assert 'AV/MiB' in page.locator('#efficiency-total').inner_text()
            assert page.locator('#timing-chart svg').count()==1
            with page.expect_download() as downloaded:
                page.get_by_role('button',name='Descargar métricas CSV').click()
            assert downloaded.value.suggested_filename=='metrics.csv'
            checks.append('training and CSV download')
            page.get_by_role('button',name='Agregación',exact=False).click()
            page.locator('#page-aggregation').wait_for(state='visible')
            assert page.locator('#aggregation-title').inner_text()=='El servidor agrega en cada ronda'
            assert not page.locator('#candidate-panel').is_visible()
            assert page.locator('#election-table tbody tr').count()>0
            assert 'Servidor' in page.locator('#aggregation-kpis').inner_text()
            page.screenshot(path=str(args.output/'centralized.png'),full_page=False)
            checks.append('centralized aggregation and real server history')
            page.locator('#run-select').select_option(delegated['id'])
            page.wait_for_function("document.querySelector('#aggregation-title').textContent.includes('cliente distinto')")
            assert page.locator('#candidate-panel').is_visible()
            assert page.locator('#candidate-table tbody tr').count()>0
            assert page.locator('#election-table tbody tr').count()>0
            assert page.locator('#election-timeline .election-event').count()>0
            page.screenshot(path=str(args.output/'delegated.png'),full_page=False)
            page.get_by_role('button',name='Vista general',exact=False).click()
            page.locator('#topology-round').select_option('1')
            assert page.locator('#phase-pipeline .pipeline-step').count()==5
            assert 'Agregador c' in page.locator('#experiment-topology').inner_text()
            assert 'No hay P2P directo' in page.locator('#topology-caption').inner_text()
            page.screenshot(path=str(args.output/'topology-delegated.png'),full_page=False,animations='disabled')
            checks.append('delegated elections and measured candidates')
            page.get_by_role('button',name='Distribución de datos',exact=False).click()
            page.locator('#dataset-inventory tbody tr').first.wait_for()
            for dataset in ('fashion_mnist','kmnist','mnist','uci_har'):
                page.locator('#dataset').select_option(dataset)
                assert page.locator('#distribution tbody tr').count()==4
            checks.append('four dataset distributions')
            page.get_by_role('button',name='IID vs non-IID',exact=False).click()
            page.locator('#compare-a').select_option(central['id'])
            page.locator('#compare-b').select_option(delegated['id'])
            page.wait_for_function("document.querySelectorAll('#compare-chart svg path.line').length===2")
            checks.append('comparison curves')
            page.get_by_role('button',name='Configuración',exact=False).click()
            page.locator('#page-settings').wait_for(state='visible')
            assert 'secret.key' not in page.locator('#config').inner_text()
            checks.append('configuration excludes secrets')
            page.set_viewport_size({'width':390,'height':844})
            page.get_by_role('button',name='Vista general',exact=False).click()
            page.screenshot(path=str(args.output/'topology-mobile.png'),full_page=True)
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            page.locator('#run-select').select_option(central['id'])
            page.wait_for_function("document.querySelector('#aggregation-title').textContent==='El servidor agrega en cada ronda'")
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            page.locator('#run-select').select_option(delegated['id'])
            page.wait_for_function("document.querySelector('#aggregation-title').textContent.includes('cliente distinto')")
            page.get_by_role('button',name='Agregación',exact=False).click()
            page.locator('#page-aggregation').wait_for(state='visible')
            assert page.evaluate('document.documentElement.scrollWidth<=innerWidth')
            page.screenshot(path=str(args.output/'mobile.png'),full_page=True)
            checks.append('mobile layout')
            page.route('**/api/runs',lambda route:route.abort())
            page.get_by_role('button',name='Actualizar ahora').click()
            page.wait_for_function("document.querySelector('#connection').textContent==='Sin conexión'")
            page.unroute('**/api/runs')
            page.get_by_role('button',name='Actualizar ahora').click()
            page.wait_for_function("document.querySelector('#connection').textContent==='Monitor conectado'")
            checks.append('connection failure and recovery')
            page.emulate_media(reduced_motion='reduce')
            page.wait_for_function("document.querySelector('#motion-toggle').getAttribute('aria-pressed')==='false'")
            assert page.locator('body').evaluate("e=>e.classList.contains('motion-disabled')")
            assert page.locator('#experiment-topology animateMotion').count()==0
            page.emulate_media(reduced_motion='no-preference')
            checks.append('system reduced motion preference')
            page.set_viewport_size({'width':1512,'height':1000})
            page.get_by_role('button',name='Vista general',exact=False).click()
            variations=set()
            for run in saved:
                detail=api('/api/run?id='+run['id'])
                config=detail['config']
                signature=(detail['dataset'],detail['architecture'],detail['strategy'],detail['partition'],config.get('experiment',{}).get('alpha'),config.get('aggregation',{}).get('method'),config.get('aggregation',{}).get('policy'))
                if signature in variations:continue
                variations.add(signature)
                page.locator('#run-select').select_option(run['id'])
                page.wait_for_function("(id)=>document.querySelector('#run-subtitle').textContent.includes(id)",arg=run['id'])
                assert page.locator('#experiment-topology svg').count()==1
                assert page.locator('#topology-tags').inner_text().startswith(detail['dataset'])
                if detail['strategy']=='logits':assert 'Datos públicos' in page.locator('#experiment-topology').inner_text()
            checks.append(f'topology across {len(variations)} recorded experiment variations')
            assert not errors,errors
            browser.close()
        result={'status':'PASS','checks':checks,'javascript_errors':errors}
        (args.output/'result.json').write_text(json.dumps(result,indent=2))
        print(json.dumps({**result,'artifacts':str(args.output)},indent=2))
    finally:
        server.terminate()
        try:server.wait(timeout=10)
        except subprocess.TimeoutExpired:server.kill();server.wait(timeout=5)
        handle.close()


if __name__=='__main__':main()
