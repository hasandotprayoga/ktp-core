//! The parts of Python's `difflib` the field logic uses, with the same results:
//! `SequenceMatcher(None, a, b).ratio()` and `get_close_matches`. No junk heuristics are needed because
//! every sequence compared here is far shorter than the 200 items where `autojunk` starts.

use std::collections::HashMap;

/// `difflib.SequenceMatcher(None, a, b).ratio()` on Unicode scalar values.
pub fn ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    2.0 * matches(&a, &b) as f64 / total as f64
}

/// Total size of the matching blocks (`sum(m.size for m in get_matching_blocks())`).
fn matches(a: &[char], b: &[char]) -> usize {
    let mut b2j: HashMap<char, Vec<usize>> = HashMap::new();
    for (j, c) in b.iter().enumerate() {
        b2j.entry(*c).or_default().push(j);
    }
    let mut total = 0;
    let mut queue = vec![(0, a.len(), 0, b.len())];
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = longest_match(a, &b2j, alo, ahi, blo, bhi);
        if k > 0 {
            total += k;
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    total
}

/// `find_longest_match`: the longest block, earliest in `a`, then earliest in `b`.
fn longest_match(
    a: &[char],
    b2j: &HashMap<char, Vec<usize>>,
    alo: usize,
    ahi: usize,
    blo: usize,
    bhi: usize,
) -> (usize, usize, usize) {
    let (mut besti, mut bestj, mut bestsize) = (alo, blo, 0);
    let mut j2len: HashMap<usize, usize> = HashMap::new();
    for (i, c) in a.iter().enumerate().take(ahi).skip(alo) {
        let mut newj2len = HashMap::new();
        if let Some(js) = b2j.get(c) {
            for &j in js {
                if j < blo {
                    continue;
                }
                if j >= bhi {
                    break;
                }
                let k = if j > 0 {
                    j2len.get(&(j - 1)).copied().unwrap_or(0)
                } else {
                    0
                } + 1;
                newj2len.insert(j, k);
                if k > bestsize {
                    besti = i + 1 - k;
                    bestj = j + 1 - k;
                    bestsize = k;
                }
            }
        }
        j2len = newj2len;
    }
    (besti, bestj, bestsize)
}

/// Upper bound of `ratio` from character counts (`quick_ratio`), to skip hopeless candidates fast.
fn quick_ratio(a: &str, b: &str) -> f64 {
    let mut avail: HashMap<char, isize> = HashMap::new();
    let mut lb = 0;
    for c in b.chars() {
        *avail.entry(c).or_default() += 1;
        lb += 1;
    }
    let mut la = 0;
    let mut m = 0;
    for c in a.chars() {
        la += 1;
        let n = avail.entry(c).or_default();
        if *n > 0 {
            m += 1;
        }
        *n -= 1;
    }
    if la + lb == 0 {
        1.0
    } else {
        2.0 * m as f64 / (la + lb) as f64
    }
}

/// `difflib.get_close_matches(word, possibilities, n=1, cutoff)`: the best candidate scoring at least
/// `cutoff`; ties go to the larger string, as Python's `heapq.nlargest` on `(score, x)` does.
pub fn closest<'a>(word: &str, possibilities: &[&'a str], cutoff: f64) -> Option<&'a str> {
    let mut best: Option<(f64, &str)> = None;
    for &x in possibilities {
        if quick_ratio(x, word) < cutoff {
            continue;
        }
        let r = ratio(x, word);
        if r < cutoff {
            continue;
        }
        let better = match best {
            None => true,
            Some((s, y)) => r > s || (r == s && x > y),
        };
        if better {
            best = Some((r, x));
        }
    }
    best.map(|(_, x)| x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ratios_match_python() {
        // Values from CPython 3.12 difflib.
        assert_eq!(ratio("RTAW", "RTRW"), 0.75);
        assert_eq!(ratio("abcd", "bcde"), 0.75);
        assert!((ratio("JAARTA", "JAKARTA") - 12.0 / 13.0).abs() < 1e-12);
        assert!((ratio("OARYAWAN SWASTA", "KARYAWAN SWASTA") - 28.0 / 30.0).abs() < 1e-12);
        assert_eq!(ratio("", ""), 1.0);
    }

    #[test]
    fn closest_prefers_best_then_larger() {
        let c = ["ISLAM", "KRISTEN", "KATOLIK"];
        assert_eq!(closest("ISLAN", &c, 0.6), Some("ISLAM"));
        assert_eq!(closest("CAM", &c, 0.6), None);
    }
}
