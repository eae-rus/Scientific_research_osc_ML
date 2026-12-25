"""Check the causal adapter without local archives or pretrained weights."""
import pytest

torch = pytest.importorskip("torch")
from osc_tools.ml.models.transformer import PhysicalKANTransformer
from osc_tools.pdr.pdr_trainer import PDRTaskHead
from osc_tools.pdr.h123_memory import H123Memory


def test_identity_lags_gradients_and_reset():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(73)
        model = PhysicalKANTransformer(
            num_input_channels=36, d_model=128, num_heads=8, num_layers=24,
            d_ff=512, signed_complex_input=True, cyclic_angle_encoding=True,
            use_provenance_embedding=True,
        )
        net = H123Memory(model, PDRTaskHead(128)).eval()
        x = torch.randn(2, 5, 36)
        p = torch.ones_like(x, dtype=torch.long)
        h, mask = net.encode(x, p)
        ref = net.head(model(x.transpose(1, 2), mode="features",
                             provenance=p.transpose(1, 2))["features"])
        empty = torch.zeros(2, 4, 195)
        hist = empty
        for i in range(5):
            out, hist = net.step(h, mask, hist)
            torch.testing.assert_close(out["logits"], ref["logits"])
            if i == 0:
                first = hist[:, -1].clone()
            if i == 3:
                torch.testing.assert_close(hist[:, 0], first)
        out["logits"].sum().backward()
        assert net.adapter[-1].weight.grad.abs().sum() > 0
        for part in (model.encoder_blocks[0], model.encoder_blocks[-1], net.head.class_head):
            assert any(t.grad is not None and t.grad.abs().sum() > 0 for t in part.parameters())
        with torch.no_grad():
            net.adapter[-1].weight.normal_(std=0.05)
            def run(memory):
                return net.step(h, mask, memory)[0]["logits"]
            torch.testing.assert_close(run(empty), ref["logits"])
            for index in range(4):
                changed = hist.clone()
                changed[0, index, 192:194] += 0.5
                diff = run(changed) - run(hist)
                assert not diff[1].any()
                assert bool(diff[0].any()) == (index in (0, 3))
    finally:
        torch.set_num_threads(threads)
