#!/usr/bin/env python3
"""
Phase 9a.2: Probe Apple Neural Engine private framework classes via PyObjC.

Loads AppleNeuralEngine.framework and introspects all methods on the
private ANE classes. This gives us the exact method signatures needed
to build the C/ObjC bridge or call directly from Python.

Usage:
    python scripts/probe_ane_pyobjc.py
"""
from __future__ import annotations

import objc
import sys


# Classes we want to introspect (discovered via objc_getClass in planning)
TARGET_CLASSES = [
    "_ANEClient",
    "_ANECompiler",
    "_ANEModel",
    "_ANEInMemoryModelDescriptor",
    "_ANEInMemoryModel",
    "_ANERequest",
    "_ANEChainingRequest",
    "_ANESharedEvents",
    "_ANEIOSurfaceObject",
    "_ANEDeviceInfo",
    "_ANEProgram",
    "_ANEProgramProcedure",
]


def load_ane_framework():
    """Load the private AppleNeuralEngine framework."""
    framework_path = (
        "/System/Library/PrivateFrameworks/"
        "AppleNeuralEngine.framework"
    )
    try:
        objc.loadBundle(
            "AppleNeuralEngine",
            bundle_path=framework_path,
            module_globals=globals(),
        )
        print(f"Loaded: {framework_path}")
        return True
    except Exception as e:
        print(f"FAILED to load framework: {e}")
        return False


def introspect_class(cls_name: str) -> dict | None:
    """Introspect a single ObjC class, returning its methods."""
    try:
        cls = objc.lookUpClass(cls_name)
    except objc.nosuchclass_error:
        return None

    info = {
        "name": cls_name,
        "superclass": None,
        "instance_methods": [],
        "class_methods": [],
    }

    # Get superclass
    try:
        superclass = cls.__bases__[0] if cls.__bases__ else None
        info["superclass"] = superclass.__name__ if superclass else "?"
    except Exception:
        info["superclass"] = "?"

    # Get all methods (instance + class)
    seen = set()
    for attr_name in sorted(dir(cls)):
        if attr_name.startswith("__") and attr_name.endswith("__"):
            continue
        try:
            attr = getattr(cls, attr_name)
            sig = ""
            if callable(attr):
                try:
                    sig = str(attr.__objc_signature__ if hasattr(attr, '__objc_signature__') else "")
                except Exception:
                    pass

                # Determine if class or instance method
                method_info = {"name": attr_name, "signature": sig}
                if attr_name not in seen:
                    seen.add(attr_name)
                    # Try to detect class methods
                    if attr_name.startswith("alloc") or attr_name.startswith("shared"):
                        info["class_methods"].append(method_info)
                    else:
                        info["instance_methods"].append(method_info)
        except Exception:
            continue

    return info


def probe_ane_client(cls_name: str = "_ANEClient"):
    """Try to get the shared ANE client singleton."""
    try:
        cls = objc.lookUpClass(cls_name)

        # Try common singleton accessors
        for accessor in ["sharedConnection", "sharedClient", "shared",
                         "defaultClient", "client"]:
            if hasattr(cls, accessor):
                print(f"\n  Trying {cls_name}.{accessor}()...")
                try:
                    client = getattr(cls, accessor)()
                    if client is not None:
                        print(f"  SUCCESS: got client = {client}")
                        print(f"  Type: {type(client)}")
                        # List methods available on the instance
                        instance_methods = [m for m in dir(client)
                                            if not m.startswith("__")]
                        print(f"  Instance methods ({len(instance_methods)}):")
                        for m in sorted(instance_methods)[:50]:
                            print(f"    - {m}")
                        return client
                    else:
                        print(f"  Returned None")
                except Exception as e:
                    print(f"  FAILED: {e}")

        # Try alloc().init()
        print(f"\n  Trying {cls_name}.alloc().init()...")
        try:
            client = cls.alloc().init()
            if client is not None:
                print(f"  SUCCESS: got client = {client}")
                return client
            else:
                print(f"  Returned None (likely needs entitlements)")
        except Exception as e:
            print(f"  FAILED: {e}")

    except objc.nosuchclass_error:
        print(f"  Class {cls_name} not found")

    return None


def main():
    print("=" * 70)
    print("PHASE 9a: Apple Neural Engine Private Framework Probe")
    print("=" * 70)

    if not load_ane_framework():
        sys.exit(1)

    print("\n" + "-" * 70)
    print("CLASS INTROSPECTION")
    print("-" * 70)

    found_classes = {}
    for cls_name in TARGET_CLASSES:
        info = introspect_class(cls_name)
        if info is None:
            print(f"\n{cls_name}: NOT FOUND")
        else:
            found_classes[cls_name] = info
            n_inst = len(info["instance_methods"])
            n_cls = len(info["class_methods"])
            print(f"\n{cls_name} (extends {info['superclass']}):")
            print(f"  {n_inst} instance methods, {n_cls} class methods")

            # Print key methods (filter for likely-useful ones)
            keywords = ["compile", "load", "unload", "evaluate", "predict",
                        "model", "mil", "MIL", "program", "surface",
                        "request", "chain", "shared", "init", "create",
                        "weight", "input", "output", "buffer", "alloc"]
            key_methods = []
            for m in info["instance_methods"] + info["class_methods"]:
                name_lower = m["name"].lower()
                if any(kw in name_lower for kw in keywords):
                    key_methods.append(m)

            if key_methods:
                print(f"  Key methods:")
                for m in key_methods[:30]:
                    sig = f" [{m['signature']}]" if m["signature"] else ""
                    print(f"    - {m['name']}{sig}")
            else:
                # Just print first 15 methods
                print(f"  First 15 methods:")
                for m in (info["instance_methods"] + info["class_methods"])[:15]:
                    print(f"    - {m['name']}")

    print("\n" + "-" * 70)
    print("ANE CLIENT SINGLETON PROBE")
    print("-" * 70)

    client = probe_ane_client()

    if client is None:
        print("\nFailed to get ANE client singleton.")
        print("This may require entitlements. Options:")
        print("  1. Ad-hoc sign Python: codesign -s - --entitlements ane.entitlements $(which python3)")
        print("  2. Build a signed helper binary")
        print("  3. Try _ANEInMemoryModelDescriptor directly (may not need client)")

    # Also try to probe _ANEInMemoryModelDescriptor directly
    print("\n" + "-" * 70)
    print("IN-MEMORY MODEL DESCRIPTOR PROBE")
    print("-" * 70)

    try:
        cls = objc.lookUpClass("_ANEInMemoryModelDescriptor")
        print(f"\n_ANEInMemoryModelDescriptor found")
        print(f"All methods:")
        for attr_name in sorted(dir(cls)):
            if attr_name.startswith("__"):
                continue
            print(f"  - {attr_name}")
    except objc.nosuchclass_error:
        print("_ANEInMemoryModelDescriptor: NOT FOUND")

    print("\n" + "-" * 70)
    print("SUMMARY")
    print("-" * 70)
    print(f"  Classes found: {len(found_classes)}/{len(TARGET_CLASSES)}")
    print(f"  ANE client:    {'OK' if client else 'FAILED (needs entitlements?)'}")
    print(f"  Missing:       {[c for c in TARGET_CLASSES if c not in found_classes]}")


if __name__ == "__main__":
    main()
