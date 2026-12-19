# Error analysis: transformer_twitter

30 misclassified test examples, sampled at random.

| Cause | Count | What it means | Example |
|---|---|---|---|
| no_signal | 10 | Nothing in the text reveals the label (neutral, or context is missing) | "Anchors at sea.." (gold: positive) |
| missed_cue | 7 | A clear sentiment word or phrase is present, but the model missed or underweighted it | "@user [ also .... I Kath'd you earlier, you never responded ]" (gold: negative; 'you never responded') |
| label_noise | 6 | The gold label looks wrong to a human reader | "Awww baby Ylona awww dream team /(" (gold: negative; 'dream team' labelled negative) |
| mixed | 5 | Positive and negative content in the same text | "harryxhood you're really pretty and I love the feel of your account so yaya that's nice we don't talk at all which is upsetting" (gold: positive; 'pretty' and 'upsetting') |
| sarcasm | 2 | The literal words say the opposite of what is meant | "@user dead" (gold: positive; 'dead' meaning very amused) |
