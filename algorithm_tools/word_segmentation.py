"""Dynamic program for segmentation, returning None if unreachable."""
def minimum_word_segmentation(text, words):
    vocab=set(words)
    if "" in vocab:
        raise ValueError("dictionary words must be nonempty")
    lengths=sorted({len(word) for word in vocab})
    costs=[None]*(len(text)+1)
    previous=[None]*(len(text)+1)
    costs[0]=0
    for end in range(1,len(text)+1):
        for width in lengths:
            start=end-width
            if start<0:
                break
            if costs[start] is not None and text[start:end] in vocab:
                candidate=costs[start]+1
                if costs[end] is None or candidate<costs[end]:
                    costs[end],previous[end]=candidate,start
    if costs[-1] is None:
        return None
    output=[]
    end=len(text)
    while end:
        start=previous[end]
        output.append(text[start:end])
        end=start
    return output[::-1]
