use std::collections::BTreeSet;
use std::path::Path;

use lampas_core::ObjectId;
use lampas_format::{
    Category, ChunkSpool, RawChunk, RawFile, Section, SectionKind, SpoolTarget, ids,
};
use lampas_model::Record;

use crate::oracle::Error;
use crate::scan::{CapturePlan, Selection};
use crate::splice::{BlockWriter, ordinal_remap, splice_block};

pub struct Rewrite {
    pub written: u64,
    pub original: u64,
    pub recordings_kept: usize,
    pub recordings_total: usize,
}

pub fn rewrite(
    input: &Path,
    output: &Path,
    plan: &CapturePlan,
    selection: &Selection,
    prune_dead: bool,
) -> Result<Rewrite, Error> {
    let recordings_kept = plan.kept_recordings(&selection.roots);
    let live = prune_dead.then(|| plan.live_resources(selection));
    let mut source = RawFile::open(input)?;
    let original = source.file_len;
    let api = source.api;
    let target = SpoolTarget::beside(output);
    let mut objects = ChunkSpool::new(&target);
    let mut contents = ChunkSpool::new(&target);
    let mut recordings = ChunkSpool::new(&target);
    let mut frames = ChunkSpool::new(&target);

    copy_verbatim(&mut source, SectionKind::Objects, &mut objects)?;
    copy_contents(&mut source, &mut contents, plan.frame, live.as_ref())?;
    copy_frames(&mut source, &mut frames, plan, selection, &recordings_kept)?;
    let count = copy_recordings(
        &mut source,
        &mut recordings,
        plan,
        selection,
        &recordings_kept,
    )?;

    let sections = [
        Section {
            kind: SectionKind::Objects,
            spool: &objects,
        },
        Section {
            kind: SectionKind::Contents,
            spool: &contents,
        },
        Section {
            kind: SectionKind::Recordings,
            spool: &recordings,
        },
        Section {
            kind: SectionKind::Frames,
            spool: &frames,
        },
    ];
    let written =
        lampas_format::write(output, api, &sections).map(|written| written.stats.stored_bytes)?;
    Ok(Rewrite {
        written,
        original,
        recordings_kept: count.0,
        recordings_total: count.1,
    })
}

fn copy_verbatim(
    source: &mut RawFile,
    kind: SectionKind,
    spool: &mut ChunkSpool,
) -> Result<(), Error> {
    let Some(section) = source.directory.find(kind) else {
        return Ok(());
    };
    for chunk in source.scan(section)? {
        let bytes = source.read_range(chunk.offset, chunk.end() - chunk.offset)?;
        spool.append_verbatim(&chunk, &bytes)?;
    }
    Ok(())
}

fn decoded_record(source: &mut RawFile, chunk: &RawChunk) -> Result<Option<Record>, Error> {
    if chunk.fragmented {
        return Ok(None);
    }
    let data = source.chunk_payload(chunk)?;
    let record = Record::decode(chunk.id, &data)?;
    Ok(Some(record))
}

fn copy_chunk(source: &mut RawFile, spool: &mut ChunkSpool, chunk: &RawChunk) -> Result<(), Error> {
    let bytes = source.read_range(chunk.offset, chunk.end() - chunk.offset)?;
    spool.append_verbatim(chunk, &bytes)?;
    Ok(())
}

fn copy_contents(
    source: &mut RawFile,
    spool: &mut ChunkSpool,
    frame: u32,
    live: Option<&BTreeSet<ObjectId>>,
) -> Result<(), Error> {
    let Some(section) = source.directory.find(SectionKind::Contents) else {
        return Ok(());
    };
    let chunks = source.scan(section)?;
    let mut keeps: Vec<bool> = Vec::with_capacity(chunks.len());
    let mut keep_current = true;
    let mut needed_keys: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
    let mut index = 0usize;
    while index < chunks.len() {
        let chunk = &chunks[index];
        let mut consumed = 1usize;
        let keep = match chunk.id {
            ids::CONTENT_HEADER => {
                keep_current = match decoded_record(source, chunk)? {
                    Some(Record::ContentHeader {
                        resource,
                        frame: snapshot_frame,
                        ..
                    }) => {
                        snapshot_frame == frame && live.is_none_or(|live| live.contains(&resource))
                    }
                    _ => true,
                };
                keep_current
            }
            ids::CONTENT | ids::CONTENT_SUMMARY => keep_current,
            _ => true,
        };
        if chunk.id == ids::CONTENT && keep {
            let (payload, used) = source.assembled_payload(&chunks, index)?;
            consumed = used;
            for step in lampas_model::vulkan::manifest::parse_manifest(&payload)? {
                if let lampas_model::vulkan::manifest::ManifestStep::Blocks { keys, .. } = step {
                    needed_keys.extend(keys);
                }
            }
        }
        for offset in 0..consumed {
            if index + offset < keeps.len() {
                keeps[index + offset] = keep;
            } else {
                keeps.push(keep);
            }
        }
        index += consumed;
    }
    let mut copied_keys: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
    for (position, chunk) in chunks.iter().enumerate() {
        let keep = keeps.get(position).copied().unwrap_or(true);
        match chunk.id {
            ids::DEDUP_INDEX => {}
            ids::DEDUP_BLOCK => {
                let payload = source.chunk_payload(chunk)?;
                if payload.len() < 16 {
                    return Err(Error::Model(lampas_model::Error::Binary(
                        lampas_core::binary::Error::LengthOverflow(payload.len()),
                    )));
                }
                let key: [u8; 16] = payload[..16]
                    .try_into()
                    .expect("lampas dedup key length is fixed");
                if needed_keys.contains(&key) && copied_keys.insert(key) {
                    copy_chunk(source, spool, chunk)?;
                }
            }
            _ => {
                if keep {
                    copy_chunk(source, spool, chunk)?;
                }
            }
        }
    }
    Ok(())
}

fn copy_frames(
    source: &mut RawFile,
    spool: &mut ChunkSpool,
    plan: &CapturePlan,
    selection: &Selection,
    recordings_kept: &BTreeSet<u32>,
) -> Result<(), Error> {
    let Some(section) = source.directory.find(SectionKind::Frames) else {
        return Ok(());
    };
    for chunk in source.scan(section)? {
        if chunk.fragmented {
            copy_chunk(source, spool, &chunk)?;
            continue;
        }
        let record = decoded_record(source, &chunk)?;
        match record {
            Some(Record::FrameBegin(index)) | Some(Record::FrameEnd(index)) => {
                if index == plan.frame {
                    copy_chunk(source, spool, &chunk)?;
                }
            }
            Some(Record::Submit(mut submission)) => {
                if plan.frame_sequences.contains(&submission.sequence) {
                    submission
                        .command_buffers
                        .retain(|recording| recordings_kept.contains(&recording.recording));
                    let payload = Record::Submit(submission)
                        .encode()
                        .expect("lampas minimize record encoding must succeed");
                    spool.push(ids::SUBMIT, Category::Metadata, &payload)?;
                }
            }
            Some(Record::Acquire(operation)) => {
                if plan.frame_sequences.contains(&operation.sequence) {
                    copy_chunk(source, spool, &chunk)?;
                }
            }
            Some(Record::Present(operation)) => {
                if plan.frame_sequences.contains(&operation.sequence) {
                    copy_chunk(source, spool, &chunk)?;
                }
            }
            Some(Record::HostEvent(operation)) => {
                if plan.frame_sequences.contains(&operation.sequence) {
                    copy_chunk(source, spool, &chunk)?;
                }
            }
            Some(Record::HostImage(operation)) => {
                if plan.frame_sequences.contains(&operation.sequence) {
                    copy_chunk(source, spool, &chunk)?;
                }
            }
            Some(Record::HostWrite(operation)) => {
                if plan.frame_sequences.contains(&operation.sequence) {
                    copy_chunk(source, spool, &chunk)?;
                }
            }
            Some(Record::QueryPoolReset(operation)) => {
                if plan.frame_sequences.contains(&operation.sequence) {
                    copy_chunk(source, spool, &chunk)?;
                }
            }
            Some(Record::SparseBind(operation)) => {
                if plan.frame_sequences.contains(&operation.sequence) {
                    copy_chunk(source, spool, &chunk)?;
                }
            }
            Some(Record::Indirect2Layout {
                recording,
                command,
                dispatch,
            }) => {
                if !recordings_kept.contains(&recording) {
                    continue;
                }
                let total = action_ordinals(plan, recording);
                let kept: BTreeSet<u32> = total
                    .iter()
                    .copied()
                    .filter(|ordinal| selection.actions.contains(&(recording, *ordinal)))
                    .collect();
                if let Some(remapped) = ordinal_remap(&total, &kept, command) {
                    let payload = Record::Indirect2Layout {
                        recording,
                        command: remapped,
                        dispatch,
                    }
                    .encode()
                    .expect("lampas minimize record encoding must succeed");
                    spool.push(ids::INDIRECT2_LAYOUT, Category::Metadata, &payload)?;
                }
            }
            _ => copy_chunk(source, spool, &chunk)?,
        }
    }
    Ok(())
}

fn action_ordinals(plan: &CapturePlan, recording: u32) -> BTreeSet<u32> {
    plan.units
        .iter()
        .filter(|unit| unit.key.0 == recording)
        .map(|unit| unit.key.1)
        .collect()
}

fn copy_recordings(
    source: &mut RawFile,
    spool: &mut ChunkSpool,
    plan: &CapturePlan,
    selection: &Selection,
    recordings_kept: &BTreeSet<u32>,
) -> Result<(usize, usize), Error> {
    let Some(section) = source.directory.find(SectionKind::Recordings) else {
        return Ok((0, 0));
    };
    let chunks = source.scan(section)?;
    let mut runs: Vec<lampas_model::CommandRun> = Vec::new();
    let mut index_chunk = None;
    for (position, chunk) in chunks.iter().enumerate() {
        if chunk.id == ids::COMMAND_INDEX {
            let (payload, _) = source.assembled_payload(&chunks, position)?;
            if let Record::CommandIndex { runs: indexed } = Record::decode(chunk.id, &payload)? {
                runs = indexed;
                index_chunk = Some(chunk);
            }
        }
    }
    if index_chunk.is_none() && !chunks.is_empty() {
        return Err(Error::MissingCommandIndex);
    }
    let total = runs.len();
    let section_base = section.offset;
    let mut indexed: Vec<(u32, u64, u64, u32)> = Vec::new();
    for (index, run) in runs.iter().enumerate() {
        if !recordings_kept.contains(&run.recording) {
            continue;
        }
        let start = section_base.checked_add(run.offset).ok_or(
            lampas_format::Error::OffsetBeyondSection {
                section: "recordings",
                offset: run.offset,
                end: section.end(),
            },
        )?;
        let end = if index + 1 < runs.len() {
            let next = runs[index + 1].offset;
            section_base
                .checked_add(next)
                .ok_or(lampas_format::Error::OffsetBeyondSection {
                    section: "recordings",
                    offset: next,
                    end: section.end(),
                })?
        } else {
            index_chunk
                .map(|chunk| chunk.offset)
                .unwrap_or(section.end())
        };
        if start < section.offset || start > end || end > section.end() {
            return Err(lampas_format::Error::OffsetBeyondSection {
                section: "recordings",
                offset: start,
                end: section.end(),
            }
            .into());
        }
        indexed.push((run.recording, start, end, run.commands));
    }
    let mut boundaries: Vec<(u64, &RawChunk)> = chunks
        .iter()
        .filter(|chunk| chunk.id != ids::COMMAND_INDEX)
        .map(|chunk| (chunk.offset, chunk))
        .collect();
    boundaries.sort_by_key(|(offset, _)| *offset);
    let mut new_runs = Vec::with_capacity(indexed.len());
    for (recording, start, end, _commands) in &indexed {
        let offset = spool.len();
        let total_actions = action_ordinals(plan, *recording);
        let deletions: BTreeSet<u32> = total_actions
            .iter()
            .copied()
            .filter(|ordinal| !selection.actions.contains(&(*recording, *ordinal)))
            .collect();
        if deletions.is_empty() {
            for (_, chunk) in boundaries
                .iter()
                .filter(|(position, _)| *position >= *start && *position < *end)
            {
                copy_chunk(source, spool, chunk)?;
            }
            new_runs.push(lampas_model::CommandRun {
                recording: *recording,
                offset,
                commands: *_commands,
            });
            continue;
        }
        let mut writer = BlockWriter::new(*recording);
        let mut fragments: Vec<u8> = Vec::new();
        let mut base = 0u32;
        for (_, chunk) in boundaries
            .iter()
            .filter(|(position, _)| *position >= *start && *position < *end)
        {
            match chunk.id {
                id if id == ids::COMMAND_BUFFER => {
                    copy_chunk(source, spool, chunk)?;
                }
                id if id == ids::COMMAND => {
                    let payload = source.chunk_payload(chunk)?;
                    fragments.extend_from_slice(&payload);
                    if !chunk.fragmented || chunk.last {
                        let payload = std::mem::take(&mut fragments);
                        base = base.saturating_add(splice_block(
                            &payload,
                            spool,
                            *recording,
                            base,
                            &deletions,
                            &mut writer,
                        )?);
                    }
                }
                _ => copy_chunk(source, spool, chunk)?,
            }
        }
        writer.seal(spool)?;
        new_runs.push(lampas_model::CommandRun {
            recording: *recording,
            offset,
            commands: writer.commands,
        });
    }
    let payload = Record::CommandIndex { runs: new_runs }
        .encode()
        .expect("lampas minimize record encoding must succeed");
    spool.push(ids::COMMAND_INDEX, Category::Command, &payload)?;
    Ok((indexed.len(), total))
}
