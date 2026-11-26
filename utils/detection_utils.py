CLASS_NAMES=["plastic_bottle","plastic_bag_wrapper","can","paper_carton","glass","plastic_cup_container"]

def summarize_detections(detections):
    counts={name:0 for name in CLASS_NAMES}
    for item in detections:
        if item["class"] in counts: counts[item["class"]]+=1
    average=sum(item["confidence"] for item in detections)/len(detections) if detections else 0.0
    return counts,average
