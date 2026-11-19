from common import *
from campaign import evaluate_candidate
m=sys.argv[1];spec=json.loads((HERE/'configs'/f'{m}-fixed.json').read_text())
receipts,summary=evaluate_candidate(m,spec['config'],BASE/'reference'/m)
dump(BASE/'reference'/m/'complete.json',dict(material=m,config=spec['config'],receipts=receipts,summary=summary))
