import numpy as np
from sklearn.cluster import KMeans
from bargcc import CentroidAuditor

x=np.array([[0.,0.],[.01,.1],[5.,5.],[5.01,5.1]])
model=KMeans(n_clusters=2,n_init=10,random_state=42).fit(x)
auditor=CentroidAuditor.from_sklearn(model)
flags,labels=auditor.certify(x,.01,.01)
print('Joint uncertainty flags:',flags)
print('Exact geometric labels:',labels)
print('Fixed-center admissible radii:',auditor.radius(x).max_radius)
result=auditor.audit_quantization(x,'float16',embedding_dtype='float16')
print('Storage certificate:',result.certified)
print('Observed changes:',result.label_changed)
