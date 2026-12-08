// Sort the distinct words once; the words with a prefix are a contiguous run starting at
// the first word >= prefix. Take up to three of them.
pub fn solve(words: Vec<String>, prefixes: Vec<String>) -> Vec<Vec<String>> {
    let mut vocab = words;
    vocab.sort_unstable();
    vocab.dedup();
    prefixes
        .iter()
        .map(|prefix| {
            let start = vocab.partition_point(|w| w.as_str() < prefix.as_str());
            vocab[start..]
                .iter()
                .take_while(|w| w.starts_with(prefix.as_str()))
                .take(3)
                .cloned()
                .collect()
        })
        .collect()
}
