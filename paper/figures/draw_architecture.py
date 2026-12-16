# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Recreate Figure 1 as vector PDF/SVG and high-resolution PNG."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
fig, ax = plt.subplots(figsize=(7.5,5.6)); fig.subplots_adjust(0,0,1,1)
ax.set(xlim=(0,10),ylim=(0,8)); ax.axis('off')
ink='#203446'; line='#456174'; blue='#edf3f7'; green='#e5f2ed'; gold='#f7f1e3'
def box(x,y,w,h,title,body,fill=blue):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.02,rounding_size=0.09',facecolor=fill,edgecolor=line,linewidth=0.9))
    ax.text(x+w/2,y+h-.16,title,ha='center',va='top',fontsize=10.1,fontweight='bold',color=ink)
    ax.text(x+w/2,y+h-.52,body,ha='center',va='top',fontsize=9.0,color=ink,linespacing=1.28)
def arrow(pts, dashed=False):
    style='--' if dashed else '-'
    if len(pts)>2: ax.add_line(Line2D([p[0] for p in pts[:-1]],[p[1] for p in pts[:-1]],color=line,linewidth=1.15,linestyle=style))
    ax.add_patch(FancyArrowPatch(pts[-2],pts[-1],arrowstyle='-|>',mutation_scale=10,linewidth=1.15,color=line,linestyle=style,shrinkA=0,shrinkB=0))
def label(x,y,t): ax.text(x,y,t,ha='center',va='center',fontsize=8.1,color=ink,bbox=dict(facecolor='white',edgecolor='none',pad=.8))
ax.text(.15,7.83,'A   Representation and research workflow',fontsize=12,fontweight='bold',color=ink,va='top')
box(.15,6.22,2.82,1.18,'Aligned inputs','Feature blocks, masks\nand supplied scores')
box(3.55,6.22,3.05,1.18,'Preprocess and fuse','Train-fitted transforms;\nmasked weighted blocks;\nparticipation-floor check')
box(7.18,6.22,2.67,1.18,'Reference partition','Train-only K-means;\nheld-out assignments')
arrow([(2.97,6.81),(3.55,6.81)]);arrow([(6.60,6.81),(7.18,6.81)])
box(.15,4.57,2.82,1.16,'Conservative bound','Upper-bound norms;\nscore radius; upward rounding',gold)
box(3.55,4.57,3.05,1.16,'Stored audit inputs','Held-out embeddings,\nfixed centroids and bound')
box(7.18,4.57,2.67,1.16,'Clustering utility','ARI and NMI; labels\nused for evaluation',green)
arrow([(4.25,6.22),(4.25,5.99),(1.56,5.99),(1.56,5.73)])
arrow([(8.50,6.22),(8.50,5.73)])
arrow([(7.18,6.46),(6.88,6.46),(6.88,5.94),(5.07,5.94),(5.07,5.73)])
arrow([(2.97,5.15),(3.55,5.15)])
ax.plot([.15,9.85],[4.27,4.27],color='#aebac2',linewidth=.8)
ax.text(.15,4.12,'B   Numerical decision verification',fontsize=12,fontweight='bold',color=ink,va='top')
box(3.55,2.40,3.05,1.13,'Hybrid interval filter','Prove nearest centroid\nand strict margin outcome')
box(.15,2.40,2.82,1.13,'Rational reference','Separate reference path;\nexact squared distances')
box(7.18,2.40,2.67,1.13,'Exact dyadic integers','Fallback or exact-only;\nno square roots',gold)
arrow([(5.07,4.57),(5.07,3.53)])
arrow([(5.07,3.77),(1.56,3.77),(1.56,3.53)],True)
arrow([(6.15,3.53),(6.15,3.80),(8.50,3.80),(8.50,3.53)]); label(7.34,3.96,'unresolved')
box(3.55,.78,3.05,1.10,'Conditional decision','Certificate and centroid index;\nnot semantic correctness',green)
arrow([(5.07,2.40),(5.07,1.88)]);label(5.64,2.17,'resolved')
arrow([(8.50,2.40),(8.50,1.33),(6.60,1.33)])
arrow([(1.56,2.40),(1.56,1.33),(3.55,1.33)],True);label(2.52,1.52,'reference check')
ax.text(.15,.46,'Scope: fixed masks, feature blocks and centroids; valid supplied score-error bound.',fontsize=8.8,color=ink,va='center')
ax.text(.15,.19,'Fusion rounding and reliability calibration are not certified. Dashed arrows: reference comparison.',fontsize=8.3,color=ink,va='center')
for ext in ('png','pdf','svg'):
    fig.savefig(Path(__file__).with_name('architecture.'+ext),dpi=450,facecolor='white')
