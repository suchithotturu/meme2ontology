"""Repeatable offline smoke demo, including one image for each meme."""
import json
from src.models import ROOT, Event, ONTOLOGY, validate_evidence
from src.graph_matcher import templates, rank
from src.ontology_extractor import extract_event
from src.inference import normalize_event, expand_entailments
from src.image_renderer import render, captions_for


def main():
    library=templates()
    output=ROOT/'outputs'
    output.mkdir(exist_ok=True)
    results=[]
    for article in json.loads((ROOT/'data/news_examples.json').read_text()):
        event=expand_entailments(normalize_event(validate_evidence(Event.model_validate(article['event']),article['text'])))
        ranking, selected=rank(event,library)
        results.append({'source':article,'event':event.model_dump(),'ranking':ranking,'selected':selected})
        print(article['title'])
        print('  '+', '.join(r['name']+' '+str(r['score']) for r in ranking))
        print('  Selected: '+(selected['name'] if selected else 'No suitable meme found'))
        if selected:
            template=next(t for t in library if t['id']==selected['template_id'])
            (output/(article['id']+'_'+template['id']+'.png')).write_bytes(render(template,captions_for(event,selected)))
    for sample in json.loads((ROOT/'data/manual_examples.json').read_text())[:3]:
        event=expand_entailments(normalize_event(extract_event(sample['text'])));ranking,selected=rank(event,library)
        assert selected, sample['name']
        template=next(t for t in library if t['id']==selected['template_id'])
        (output/('fictional_'+template['id']+'.png')).write_bytes(render(template,captions_for(event,selected)))
        results.append({'source':sample,'event':event.model_dump(),'ranking':ranking,'selected':selected})
    (output/'demo_results.json').write_text(json.dumps({'ontology_version':ONTOLOGY['version'],'config':{'threshold':.7,'allow_inferred':True,'penalty':1.,'essential_gate':True},'examples':results},indent=2))
    print('Images and structured results: '+str(output))


if __name__=='__main__':
    main()
