import unittest
from shared.utils.ltx25_msr_vae import encode_chunks, select_encode_chunk, MIN_HEADROOM_BYTES


class MSRVAEChunkTests(unittest.TestCase):
    def test_chunk_partition(self):
        for frames in range(9, 82, 8):
            for size in (4, 8):
                chunks = encode_chunks(frames, size)
                self.assertEqual(chunks[0], (0, 1))
                self.assertEqual([i for a,b in chunks for i in range(a,b)], list(range(frames)))
                self.assertTrue(all(b-a <= size for a,b in chunks))
        self.assertEqual(len(encode_chunks(73, 4)), 19)
        self.assertEqual(len(encode_chunks(73, 8)), 10)

    def test_selection_and_guards(self):
        args = dict(capability=(7,0), frames=73, width=832, height=448,
                    available_bytes=MIN_HEADROOM_BYTES, streamed=True)
        self.assertEqual(select_encode_chunk("8", **args), (8,"eligible"))
        self.assertEqual(select_encode_chunk("4", **args), (4,"default"))
        for overrides in (dict(capability=(8,0)), dict(frames=89),
                          dict(width=1280), dict(available_bytes=MIN_HEADROOM_BYTES-1),
                          dict(streamed=False)):
            self.assertEqual(select_encode_chunk("8", **dict(args, **overrides))[0], 4)
        with self.assertRaises(ValueError):
            select_encode_chunk("16", **args)
        with self.assertRaises(ValueError):
            encode_chunks(73, 16)


if __name__ == "__main__":
    unittest.main()
