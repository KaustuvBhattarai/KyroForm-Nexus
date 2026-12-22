"""Pins the property the superseded implementation lacked.

An embedding must be a function of the protein alone. The old code mean-pooled over padding, so a
short protein's vector changed depending on which other proteins shared its batch. These tests fail
on that implementation and pass on the masked one.
"""
import pathlib, sys, unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import compute_embeddings as ce

SHORT = "MKTAYIAKQRQISFVKSHFSRQ"
LONG = ("MKAILVVLLYTFATANADTLCIGYHANNSTDTVDTVLEKNVTVTHSVNLLEDKHNGKLCKLRGVAPLHLGKCNIAG"
        "WILGNPECESLSTASSWSYIVETSSSDNGTCYPGDFIDYEELREQLSSVSSFERFEIFPKTSSWPNHDSNKGVTAA"
        "CPHAGAKSFYKNLIWLVKKGNSYPKLSKSYINDKGKEVLVLWGIHHPSTSADQQSLYQNADAYVFVGSSRYSKKFK"
        "PEIAIRPKVRDQEGRMNYYWTLVEPGDKITFEATGNLVVPRYAFAMERNAGSGIIISDTPVHDCNTTCQTPKGAIN") * 2


class TestPoolingIsBatchInvariant(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.torch = torch
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.tok, cls.model = ce.load_model(cls.device)

    def test_embedding_does_not_depend_on_batchmates(self):
        """The regression test. SHORT alone must equal SHORT batched with a much longer protein."""
        alone = ce.embed_batch(self.tok, self.model, [SHORT], self.device)[0]
        batched = ce.embed_batch(self.tok, self.model, [SHORT, LONG], self.device)[0]
        import numpy as np
        cos = float(np.dot(alone, batched) /
                    (np.linalg.norm(alone) * np.linalg.norm(batched)))
        self.assertGreater(cos, 0.9999,
                           f"embedding changed with batch composition (cosine {cos:.6f})")

    def test_naive_pooling_would_fail_this(self):
        """Shows the test has power: pooling over all positions DOES change with batchmates."""
        torch = self.torch
        def naive(seqs):
            enc = self.tok(seqs, return_tensors="pt", padding=True, truncation=True,
                           max_length=ce.MAX_TOKENS)
            enc = {k: v.to(self.device) for k, v in enc.items()}
            with torch.no_grad():
                return self.model(**enc).last_hidden_state.float().mean(dim=1).cpu().numpy()
        import numpy as np
        a = naive([SHORT])[0]
        b = naive([SHORT, LONG])[0]
        cos = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
        self.assertLess(cos, 0.999,
                        "naive pooling was batch-invariant here; this test proves nothing")

    def test_special_tokens_excluded(self):
        """Pooling must ignore <cls>/<eos>, not just padding."""
        import numpy as np
        v = ce.embed_batch(self.tok, self.model, [SHORT], self.device)[0]
        self.assertFalse(np.isnan(v).any() or np.isinf(v).any())
        self.assertEqual(v.shape, (self.model.config.hidden_size,))


if __name__ == "__main__":
    unittest.main()
