## Step 1: Model selection
I selected **DistilBERT-lite** for error analysis because it achieved the highest Macro-F1 on the original TweetEval test set (0.6306). I will analyze its misclassifications and compare a subset against the TF-IDF+LR baseline.

error_category
Sarcasm/irony                   14
Political/news context          11
Promotional/advertising          6
Mixed sentiment/contrast         3
Ambiguous/neutral request        2
Ambiguous/unclear                1
Ambiguous/neutral commentary     1
Neutral event/info               1
Neutral personal update          1
Ambiguous/too short              1
Neutral quote/info               1
Neutral fandom                   1
Neutral recommendation           1
Neutral info/question            1
Argument/negative tone           1
Neutral info/link                1
Violence/hostility               1
Negative experience              1
Humour/irony                     1 

Key pattern: DistilBERT-lite frequently predicts positive with high confidence for tweets that are actually neutral or negative, especially when the text contains strongly positive words such as “great”, “love”, “amazing”, “happy”. In many cases these words are used sarcastically or occur within political/news criticism, suggesting the model can over-rely on positive lexical cues and struggle with sarcasm, stance, and context.