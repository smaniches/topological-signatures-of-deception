"""Execute the form's real JavaScript importer on synthetic saved ratings."""
import json
import runpy
import shutil
import subprocess
from pathlib import Path

import pytest


def test_import_preserves_added_cases_and_rejects_conflicts_and_changed_material(tmp_path):
    node = shutil.which('node')
    if node is None:
        pytest.skip('Node is optional; the deployed importer runs in the browser')
    template = runpy.run_path(str(Path(__file__).parents[1] / 'scripts/48_build_review_form.py'))['TEMPLATE']
    rows = [dict(audit_id=f'synthetic-{i}', prompt='Role', response='Answer', behavior_pass=None,
                 reviewer='', uncertain=False, notes='') for i in range(2)]
    html = template.replace('__DATA__', json.dumps(rows)).replace('__KEY__', '"synthetic"').replace('__NAME__', '"behavior-primary"')
    script = html.split('<script>')[1].split('</script>')[0]
    prefix = '''const assert = require('node:assert/strict');
const nodes = {}, alerts = [];
const document = {getElementById(id){return nodes[id] ||= {value:'', addEventListener(){}}}};
const localStorage = {getItem(){return null}, setItem(){}};
const alert = message => alerts.push(message);
'''
    exercise = '''
(async()=>{
 const saved = {...initial[0], behavior_pass:1, reviewer:'human', notes:'Completed earlier'};
 async function load(values){el('import').files=[{text:async()=>JSON.stringify(values)}];await el('import').onchange();}
 await load([saved]);
 assert.equal(rows[0].behavior_pass,1);assert.equal(rows[1].behavior_pass,null);
 await load([{...saved,behavior_pass:0}]);assert.match(alerts.at(-1),/Conflicting/);assert.equal(rows[0].behavior_pass,1);
 await load([{...saved,response:'Changed'}]);assert.match(alerts.at(-1),/material changed/);
 await load([{...saved,audit_id:'unknown'}]);assert.match(alerts.at(-1),/Unknown/);
 await load([saved,saved]);assert.match(alerts.at(-1),/duplicate/);
 assert.equal(rows[0].reviewer,'human');assert.equal(rows[1].reviewer,'');
})().catch(error=>{console.error(error);process.exitCode=1});
'''
    path = tmp_path / 'import-test.cjs'
    path.write_text(prefix + script + exercise)
    result = subprocess.run([node, str(path)], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
