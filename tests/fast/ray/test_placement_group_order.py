from miles.ray.placement_group import _sort_bundle_infos

# A 1-GPU node whose IP sorts first next to an 8-GPU node, with Ray's bundle indices interleaved.
_SMALL_NODE = "10.0.0.1"
_LARGE_NODE = "10.0.0.2"
_HETEROGENEOUS_BUNDLES = [
    (0, _LARGE_NODE, 3),
    (1, _SMALL_NODE, 0),
    (2, _LARGE_NODE, 0),
    (3, _LARGE_NODE, 7),
    (4, _LARGE_NODE, 1),
    (5, _LARGE_NODE, 6),
    (6, _LARGE_NODE, 2),
    (7, _LARGE_NODE, 5),
    (8, _LARGE_NODE, 4),
]


def _nodes_and_gpus(bundle_infos: list[tuple[int, str, int]]) -> list[tuple[str, int]]:
    return [(node, gpu_id) for _, node, gpu_id in bundle_infos]


class TestSortBundleInfos:
    def test_the_default_order_is_by_node_ip_then_gpu_id(self):
        """Without the flag nothing changes: the small node's IP sorts first, so it takes the first GPU."""
        ordered = _sort_bundle_infos(_HETEROGENEOUS_BUNDLES, largest_node_first=False)

        assert _nodes_and_gpus(ordered) == [(_SMALL_NODE, 0)] + [(_LARGE_NODE, gpu_id) for gpu_id in range(8)]
        assert [index for index, _, _ in ordered] == [1, 2, 4, 6, 0, 8, 7, 5, 3]

    def test_the_largest_node_comes_first_even_when_a_smaller_node_has_the_lower_ip(self):
        """The trainer takes the leading GPUs, so all eight of them land on the 8-GPU node."""
        ordered = _sort_bundle_infos(_HETEROGENEOUS_BUNDLES, largest_node_first=True)

        assert _nodes_and_gpus(ordered) == [(_LARGE_NODE, gpu_id) for gpu_id in range(8)] + [(_SMALL_NODE, 0)]
        assert [index for index, _, _ in ordered] == [2, 4, 6, 0, 8, 7, 5, 3, 1]

    def test_nodes_with_equally_many_bundles_keep_their_ip_order(self):
        """Only the bundle count reorders nodes; between equal nodes the IP decides, compared as numbers."""
        bundle_infos = [
            (0, "10.0.0.10", 1),
            (1, "10.0.0.9", 1),
            (2, "10.0.0.1", 0),
            (3, "10.0.0.10", 0),
            (4, "10.0.0.9", 0),
        ]

        ordered = _sort_bundle_infos(bundle_infos, largest_node_first=True)

        assert _nodes_and_gpus(ordered) == [
            ("10.0.0.9", 0),
            ("10.0.0.9", 1),
            ("10.0.0.10", 0),
            ("10.0.0.10", 1),
            ("10.0.0.1", 0),
        ]

    def test_nodes_of_one_size_are_ordered_as_without_the_flag(self):
        """The flag only matters when the nodes differ in size."""
        bundle_infos = [(0, "10.0.0.2", 1), (1, "10.0.0.1", 1), (2, "10.0.0.2", 0), (3, "10.0.0.1", 0)]

        assert _sort_bundle_infos(bundle_infos, largest_node_first=True) == _sort_bundle_infos(
            bundle_infos, largest_node_first=False
        )
