from io import BytesIO
from PIL import Image
from src.models import ROOT
from src.graph_matcher import templates,rank
from src.ontology_extractor import extract_rules
from src.image_renderer import render,captions_for
from src.news_retrieval import parse_rss
import json


def test_rss_dedup_and_html():
    xml='''<rss><channel><item><title>Company expands</title><link>https://example.com/1</link><description>&lt;b&gt;News&lt;/b&gt;</description></item><item><title>Company expands</title><link>https://example.com/2</link></item><item><title>New museum opens</title><link>javascript:bad</link></item></channel></rss>'''
    items=parse_rss(xml)
    assert len(items)==1
    assert items[0]['summary']=='News'


def test_png_exports_for_all_templates():
    library=templates()
    for sample in json.loads((ROOT/'data/manual_examples.json').read_text())[:3]:
        event=extract_rules(sample['text']);_,selected=rank(event,library)
        template=next(t for t in library if t['id']==selected['template_id'])
        output=render(template,captions_for(event,selected))
        image=Image.open(BytesIO(output));image.verify()
        assert image.format=='PNG'


def test_caption_labels_trim_whitespace_and_shorten_long_values():
    from src.models import Event
    event=Event(summary='label',entities=[{'id':'a','label':'  a very long label\n'+'repeated words '*10,'type':'Agent'}],relations=[])
    caption=captions_for(event,{'mapping':{'A':'a','B':None}})
    assert len(caption['A'])<=80 and caption['A'].endswith('…')
    assert '\n' not in caption['A'] and caption['B']==''
