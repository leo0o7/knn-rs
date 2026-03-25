use std::{cmp::Ordering, collections::BinaryHeap};

type Distance = fn(&[f32], &[f32]) -> f32;

fn euclidean_distance(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(
        a.len(),
        b.len(),
        "Vectors must have the same dimension to compute euclidean distance"
    );

    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).powi(2))
        .sum::<f32>()
        .sqrt()
}

struct Link<'a> {
    vec: &'a [f32],
    distance: f32,
}

impl Link<'_> {
    fn new<'a>(vec: &'a [f32], distance: f32) -> Link<'a> {
        Link { vec, distance }
    }

    fn new_with_distance<'a>(vec: &'a [f32], from: &[f32], distance_fn: Distance) -> Link<'a> {
        Link::new(vec, distance_fn(vec, from))
    }
}
impl<'a> PartialEq for Link<'a> {
    fn eq(&self, other: &Self) -> bool {
        self.distance == other.distance
    }
}
impl<'a> Eq for Link<'a> {}
impl<'a> Ord for Link<'a> {
    fn cmp(&self, other: &Self) -> Ordering {
        self.distance.total_cmp(&other.distance)
    }
}
impl<'a> PartialOrd for Link<'a> {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

type Vecf = Vec<f32>;

struct Knn {
    data: Vec<Vecf>,
}

impl Knn {
    fn new() -> Knn {
        Knn { data: Vec::new() }
    }

    fn insert(&mut self, vec: Vecf) {
        self.data.push(vec);
    }

    fn k_closest(&self, from: Vecf, k: usize, distance_fn: Option<Distance>) -> Vec<Link<'_>> {
        let distance_fn = match distance_fn {
            Some(d) => d,
            None => euclidean_distance,
        };

        let mut pq: BinaryHeap<Link> = BinaryHeap::with_capacity(k);

        for v in self.data.iter() {
            let link = Link::new_with_distance(v, &from, distance_fn);
            pq.push(link);

            if pq.len() > k {
                pq.pop();
            }
        }

        pq.into_sorted_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::Knn;

    #[test]
    fn test_knn() {
        let mut knn = Knn::new();
        knn.insert(vec![0.0, 0.0]);
        knn.insert(vec![1.0, 1.0]);
        knn.insert(vec![2.0, 2.0]);

        let from = vec![1.0, 1.0];
        let k = 2;
        let closest = knn.k_closest(from, k, None);

        let expected_distances = [0.0, 2.0_f32.sqrt()];
        assert_eq!(closest.len(), k);
        assert!(closest[0].distance == expected_distances[0]);
        assert!(closest[1].distance == expected_distances[1]);
    }

    #[test]
    fn test_k_larger_than_number_of_entries() {
        let mut knn = Knn::new();
        knn.insert(vec![1.0]);
        knn.insert(vec![2.0]);

        let closest = knn.k_closest(vec![0.0], 10, None);
        assert_eq!(closest.len(), 2);
    }

    #[test]
    fn test_duplicate() {
        let mut knn = Knn::new();
        knn.insert(vec![0.0]);
        knn.insert(vec![2.0]);
        knn.insert(vec![2.0]);
        knn.insert(vec![4.0]);

        let from = vec![2.0];
        let k = 3;
        let closest = knn.k_closest(from, k, None);

        assert_eq!(closest.len(), k);

        assert!(closest[0].distance == 0.0);
        assert!(closest[1].distance == 0.0);
        assert!(closest[2].distance == 2.0);
    }
}
