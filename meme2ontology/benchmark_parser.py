"""Reproduce correctness, role assignments, and measured local latency.

The trained parser is evaluated with its legacy adapter DISABLED.
The cases are a development benchmark, not a held-out evaluation set.
"""
import json
from statistics import median
from time import perf_counter
from src.models import ROOT,ONTOLOGY
from src.semantic_parser import extract_trained,analyze,pipeline,PARSER_VERSION,parse_details
from src.language_rules import extract_language
from src.graph_matcher import rank,templates
from src.image_renderer import render,captions_for


def main():
    started=perf_counter();pipeline();load_ms=(perf_counter()-started)*1000
    fixture=json.loads((ROOT/'data/parser_benchmark.json').read_text())
    library=templates()
    rows=[]
    for case in fixture['cases']:
        output={'id':case['id'],'text':case['text'],'expected':case['expected_template']}
        for name,extract in [('trained',lambda text:extract_trained(text,False)),('legacy',extract_language)]:
            timings=[]
            for _ in range(5):
                if name=='trained':analyze.cache_clear()
                started=perf_counter()
                event=extract(case['text']);ranking,selected=rank(event,library)
                timings.append((perf_counter()-started)*1000)
            actual=selected['template_id'] if selected else None
            labels={e.id:e.label for e in event.entities}
            mapping={k:labels.get(v) for k,v in selected['mapping'].items()} if selected else None
            correct=actual==case['expected_template']
            if selected and name=='trained':
                correct=correct and all(case[field].casefold() in mapping[role].casefold() for field,role in [('actor','A'),('existing','B'),('alternative','C')])
            output[name]={'selected':actual,'score':selected['score'] if selected else ranking[0]['score'],
                          'mapping':mapping,'correct':correct,'median_uncached_extract_and_match_ms':round(median(timings),3)}
        rows.append(output)
        print(case['id'], 'PASS' if output['trained']['correct'] else 'FAIL', output['trained']['selected'],output['trained']['mapping'])
    report={'ontology_version':ONTOLOGY['version'],'engine':PARSER_VERSION,'legacy_adapter_enabled':False,
            'notice':fixture['description'],'model_import_and_load_ms':round(load_ms,3),
            'summary':{name:{'correct':sum(row[name]['correct'] for row in rows),'total':len(rows),
                       'median_uncached_extract_and_match_ms':round(median(row[name]['median_uncached_extract_and_match_ms'] for row in rows),3)} for name in ['trained','legacy']},'cases':rows}
    folder=ROOT/'outputs';folder.mkdir(exist_ok=True)
    (folder/'parser_benchmark.json').write_text(json.dumps(report,indent=2))
    target=fixture['cases'][0]
    event=extract_trained(target['text'],False);_,selected=rank(event,library)
    if selected:
        template=next(t for t in library if t['id']==selected['template_id'])
        (folder/'dmk_distracted_boyfriend.png').write_bytes(render(template,captions_for(event,selected)))
        (folder/'dmk_parse.json').write_text(json.dumps({'event':event.model_dump(),'parser':parse_details(target['text']),'match':selected},indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='cases'},indent=2))
    assert all(row['trained']['correct'] for row in rows),'Trained-parser benchmark failed'
    return report


if __name__=='__main__':
    main()
