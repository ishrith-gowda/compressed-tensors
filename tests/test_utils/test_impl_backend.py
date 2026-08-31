# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import itertools

import pytest
import torch
from compressed_tensors.utils import impl_backend
from compressed_tensors.utils.impl_backend import ImplBackend


@pytest.fixture(autouse=True)
def isolate_registry():
    """
    Restore the class level registries after each test.

    `ImplBackend` keeps `_backends` and `_fn_registry` as mutable class
    attributes, so a test that registers a backend would otherwise leak into
    every later test and trip the unique name check.
    """
    backends = {name: list(entries) for name, entries in ImplBackend._backends.items()}
    fn_registry = dict(ImplBackend._fn_registry)
    yield
    ImplBackend._backends = backends
    ImplBackend._fn_registry = fn_registry


def _probe_devices():
    """Devices to evaluate requirements against, including any accelerator."""
    devices = [torch.device("cpu"), torch.device("meta")]
    if torch.accelerator.is_available():
        devices.append(torch.device(torch.accelerator.current_accelerator().type, 0))
    return devices


def _probes():
    """Representative inputs spanning the properties requirements read."""
    dtypes = [torch.float32, torch.bfloat16, torch.float8_e4m3fn]
    return [
        torch.empty(0, device=device, dtype=dtype)
        for device, dtype in itertools.product(_probe_devices(), dtypes)
    ]


def _backend(name):
    """Build a uniquely named backend that reports which backend ran."""

    def impl(x):
        return name

    impl.__name__ = name
    return impl


def _overlapping_requirements(name, probes):
    """
    Find probes for which more than one backend requirement holds.

    Two backends registered under the same name are expected to partition the
    input space between them. When they do, at most one requirement can hold
    for any input, dispatch does not depend on the order the backends were
    registered, and the `priority` field is not load bearing.

    :param name: operation name to check
    :param probes: inputs to evaluate every requirement against
    :return: list of (probe, [backend names]) for probes with multiple matches
    """
    entries = ImplBackend._backends.get(name, [])
    conflicts = []
    for probe in probes:
        matched = [fn.__name__ for fn, req, _ in entries if req(probe)]
        if len(matched) > 1:
            conflicts.append((probe, matched))
    return conflicts


def test_entrypoint_dispatches_to_backend_when_requirement_holds():
    @ImplBackend.register("op", lambda x: x.device.type == "cpu", 0)
    def op_cpu(x):
        return "backend"

    @ImplBackend.entrypoint("op")
    def op(x):
        return "fallback"

    assert op(torch.empty(0)) == "backend"


def test_entrypoint_falls_back_when_no_requirement_holds():
    @ImplBackend.register("op", lambda x: x.device.type == "meta", 0)
    def op_meta(x):
        return "backend"

    @ImplBackend.entrypoint("op")
    def op(x):
        return "fallback"

    assert op(torch.empty(0)) == "fallback"


def test_disabled_backend_is_skipped_by_dispatch_but_stays_callable():
    """`priority="disable"` takes a backend out of dispatch without taking away
    the ability to exercise it, which is what `call` is documented for."""

    @ImplBackend.register("op", lambda x: True, "disable")
    def op_disabled(x):
        return "backend"

    @ImplBackend.entrypoint("op")
    def op(x):
        return "fallback"

    assert op(torch.empty(0)) == "fallback"
    assert "op" not in ImplBackend._backends
    assert ImplBackend.call("op_disabled", torch.empty(0)) == "backend"


def test_disabled_backend_still_participates_in_name_uniqueness():
    """A disabled name is still taken, so re-using it fails loudly now rather
    than at the moment the backend is re-enabled."""

    @ImplBackend.register("op_a", lambda x: True, "disable")
    def duplicate(x):
        return "a"

    with pytest.raises(ValueError, match="already"):

        @ImplBackend.register("op_b", lambda x: True, 0)
        def duplicate(x):  # noqa: F811
            return "b"


def test_call_invokes_a_backend_regardless_of_its_requirement():
    @ImplBackend.register("op", lambda x: False, 0)
    def op_never(x):
        return "backend"

    @ImplBackend.entrypoint("op")
    def op(x):
        return "fallback"

    assert op(torch.empty(0)) == "fallback"
    assert ImplBackend.call("op_never", torch.empty(0)) == "backend"


def test_call_raises_for_unknown_name():
    """The error names the missing backend and lists what is available."""
    with pytest.raises(KeyError, match="No registered backend named"):
        ImplBackend.call("not_registered")


def test_duplicate_backend_name_raises():
    @ImplBackend.entrypoint("op")
    def duplicated(x):
        return "fallback"

    with pytest.raises(ValueError, match="already"):

        @ImplBackend.register("other_op", lambda x: True, 0)
        def duplicated(x):  # noqa: F811
            return "backend"


def test_enforce_eager_skips_registered_backends(monkeypatch):
    @ImplBackend.register("op", lambda x: True, 0)
    def op_always(x):
        return "backend"

    @ImplBackend.entrypoint("op")
    def op(x):
        return "fallback"

    assert op(torch.empty(0)) == "backend"
    monkeypatch.setattr(impl_backend, "ENFORCE_EAGER", True)
    assert op(torch.empty(0)) == "fallback"


@pytest.mark.parametrize("reverse", [False, True], ids=["in_order", "reversed"])
def test_disjoint_requirements_dispatch_independent_of_registration_order(reverse):
    """
    Registration order does not change dispatch when requirements are disjoint.

    This is the property that makes `priority` redundant: priority only breaks
    ties between backends that can both accept the same input.
    """
    registrations = [
        ("op_cpu", lambda x: x.device.type == "cpu"),
        ("op_meta", lambda x: x.device.type == "meta"),
    ]
    if reverse:
        registrations.reverse()

    for name, req in registrations:
        ImplBackend.register("op", req, 0)(_backend(name))

    @ImplBackend.entrypoint("op")
    def op(x):
        return "fallback"

    assert not _overlapping_requirements("op", _probes())
    assert op(torch.empty(0, device="cpu")) == "op_cpu"
    assert op(torch.empty(0, device="meta")) == "op_meta"


def test_overlap_detection_reports_backends_that_both_accept_an_input():
    """The disjointness check below is only meaningful if it can fail."""
    ImplBackend.register("op", lambda x: True, 0)(_backend("op_any"))
    ImplBackend.register("op", lambda x: not x.is_cuda, 0)(_backend("op_cpu_too"))

    conflicts = _overlapping_requirements("op", _probes())
    assert conflicts, "expected overlapping requirements to be reported"
    _, matched = conflicts[0]
    assert sorted(matched) == ["op_any", "op_cpu_too"]


def test_registered_backend_requirements_are_disjoint():
    """
    Guards every op registered in this build against overlapping requirements.

    Fails the moment a second backend is registered whose requirement can hold
    at the same time as an existing one, which is when dispatch would start
    depending on `priority` and on registration order.
    """
    # imported for their registration side effects
    import compressed_tensors.compressors.nvfp4.helpers  # noqa: F401
    import compressed_tensors.quantization.lifecycle.forward_helpers  # noqa: F401
    import compressed_tensors.quantization.utils.fp4_utils  # noqa: F401

    probes = _probes()
    assert ImplBackend._backends, "expected at least one registered backend"
    for name in sorted(ImplBackend._backends):
        conflicts = _overlapping_requirements(name, probes)
        assert (
            not conflicts
        ), f"backends for {name!r} both accept the same input: " + "; ".join(
            f"{tuple(p.shape)} {p.dtype} on {p.device} -> {matched}"
            for p, matched in conflicts
        )
