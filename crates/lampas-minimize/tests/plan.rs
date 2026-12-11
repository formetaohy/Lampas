use std::collections::{BTreeMap, BTreeSet};

use lampas_core::{GraphicsApi, ObjectId};
use lampas_frame::Capture;
use lampas_minimize::scan::{CapturePlan, Unit};

fn unit(
    key: (u32, u32),
    reads: Option<BTreeSet<ObjectId>>,
    writes: Option<BTreeSet<ObjectId>>,
) -> Unit {
    Unit {
        key,
        execution: 0,
        reads,
        writes,
    }
}

fn id(raw: u32) -> ObjectId {
    ObjectId::from_raw(raw)
}

fn plan_with_units() -> CapturePlan {
    let mut closures = BTreeMap::new();
    closures.insert(1, BTreeSet::from([2, 3]));
    closures.insert(2, BTreeSet::from([3]));
    CapturePlan {
        capture: Capture::blank(GraphicsApi::Vulkan),
        frame: 4,
        roots: vec![1, 2, 3],
        children: BTreeMap::new(),
        closures,
        units: vec![
            unit(
                (1, 0),
                Some(BTreeSet::from([id(10)])),
                Some(BTreeSet::new()),
            ),
            unit(
                (1, 1),
                Some(BTreeSet::new()),
                Some(BTreeSet::from([id(11)])),
            ),
            unit(
                (2, 0),
                Some(BTreeSet::from([id(12)])),
                Some(BTreeSet::from([id(12)])),
            ),
            unit((3, 0), None, None),
        ],
        structural: BTreeSet::from([id(100)]),
        op_resources: BTreeSet::from([id(101)]),
        frame_sequences: BTreeSet::new(),
        fallback: false,
    }
}

#[test]
fn plan_frame_reports_stored_frame() {
    assert_eq!(plan_with_units().frame(), 4);
}

#[test]
fn plan_full_selects_every_root_and_unit() {
    let full = plan_with_units().full();
    assert_eq!(full.roots, BTreeSet::from([1, 2, 3]));
    assert_eq!(
        full.actions,
        BTreeSet::from([(1, 0), (1, 1), (2, 0), (3, 0)])
    );
}

#[test]
fn plan_kept_recordings_includes_closure() {
    let plan = plan_with_units();
    assert_eq!(plan.kept_recordings(&BTreeSet::new()), BTreeSet::new());
    assert_eq!(
        plan.kept_recordings(&BTreeSet::from([3])),
        BTreeSet::from([3])
    );
    assert_eq!(
        plan.kept_recordings(&BTreeSet::from([2])),
        BTreeSet::from([2, 3])
    );
    assert_eq!(
        plan.kept_recordings(&BTreeSet::from([1])),
        BTreeSet::from([1, 2, 3])
    );
    assert_eq!(
        plan.kept_recordings(&BTreeSet::from([1, 3])),
        BTreeSet::from([1, 2, 3])
    );
}

#[test]
fn plan_selection_from_roots_filters_actions_by_recording() {
    let plan = plan_with_units();
    let only_two = plan.selection_from_roots(&BTreeSet::from([2]));
    assert_eq!(only_two.roots, BTreeSet::from([2]));
    assert_eq!(only_two.actions, BTreeSet::from([(2, 0), (3, 0)]));
    let only_one = plan.selection_from_roots(&BTreeSet::from([1]));
    assert_eq!(
        only_one.actions,
        BTreeSet::from([(1, 0), (1, 1), (2, 0), (3, 0)])
    );
    let none = plan.selection_from_roots(&BTreeSet::new());
    assert!(none.roots.is_empty());
    assert!(none.actions.is_empty());
}

#[test]
fn plan_live_resources_collects_selected_unit_accesses() {
    let plan = plan_with_units();
    let selection = lampas_minimize::Selection {
        roots: BTreeSet::from([1]),
        actions: BTreeSet::from([(1, 0), (1, 1)]),
    };
    assert_eq!(
        plan.live_resources(&selection),
        BTreeSet::from([id(10), id(11), id(100), id(101)])
    );
}

#[test]
fn plan_live_resources_excludes_unselected_unit_accesses() {
    let plan = plan_with_units();
    let selection = lampas_minimize::Selection {
        roots: BTreeSet::from([1]),
        actions: BTreeSet::from([(1, 0)]),
    };
    let live = plan.live_resources(&selection);
    assert!(live.contains(&id(10)));
    assert!(!live.contains(&id(11)));
    assert!(!live.contains(&id(12)));
}

#[test]
fn plan_live_resources_with_unknown_access_keeps_structural_set() {
    let plan = plan_with_units();
    let selection = lampas_minimize::Selection {
        roots: BTreeSet::from([3]),
        actions: BTreeSet::from([(1, 0), (3, 0)]),
    };
    assert_eq!(
        plan.live_resources(&selection),
        BTreeSet::from([id(10), id(100), id(101)])
    );
}

#[test]
fn plan_live_resources_fallback_keeps_structural_set() {
    let mut plan = plan_with_units();
    plan.fallback = true;
    let selection = plan.full();
    assert_eq!(
        plan.live_resources(&selection),
        BTreeSet::from([id(100), id(101)])
    );
}
