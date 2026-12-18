from __future__ import annotations

import pytest
from PIL import Image

from panocrawler.tools import training_pairs


class TestSameSequencePairSelector:
    def _record(self, pano_id: str, lat: float, lon: float, search_point_id: str = "seqA"):
        return training_pairs.PanoramaRecord(
            pano_id=pano_id,
            lat=lat,
            lon=lon,
            search_point_id=search_point_id,
        )

    def test_same_sequence_yields_only_intra_group_pairs(self):
        records = [
            self._record("a1", 0.0, 0.0, search_point_id="seqA"),
            self._record("a2", 0.0, 0.0001, search_point_id="seqA"),
            self._record("b1", 10.0, 10.0, search_point_id="seqB"),
            self._record("b2", 10.0, 10.0001, search_point_id="seqB"),
            self._record("legacy", 5.0, 5.0, search_point_id="unknown"),
        ]
        pairs = list(training_pairs.SameSequencePairSelector().select(records))
        ids = {(pair[0].pano_id, pair[1].pano_id) for pair in pairs}
        assert ("a1", "a2") in ids
        assert ("b1", "b2") in ids
        assert not any(
            {"a1", "a2"} & {a.pano_id, b.pano_id} == {a.pano_id, b.pano_id}
            and {a.pano_id, b.pano_id} & {"b1", "b2"}
            for a, b in pairs
        )
        assert not any("legacy" in (a.pano_id, b.pano_id) for a, b in pairs)

    def test_same_sequence_skips_singletons(self):
        records = [
            self._record("solo", 0.0, 0.0, search_point_id="lonely"),
            self._record("a1", 1.0, 1.0, search_point_id="seqA"),
            self._record("a2", 1.0, 1.0001, search_point_id="seqA"),
        ]
        pairs = list(training_pairs.SameSequencePairSelector().select(records))
        assert len(pairs) == 1
        assert {pairs[0][0].pano_id, pairs[0][1].pano_id} == {"a1", "a2"}

    def test_same_sequence_with_distance_filter_drops_far_pairs(self):
        records = [
            self._record("near1", 0.0, 0.0, search_point_id="seqA"),
            self._record("near2", 0.0, 1e-6, search_point_id="seqA"),
            self._record("far", 10.0, 10.0, search_point_id="seqA"),
        ]
        selector = training_pairs.SameSequencePairSelector(
            distance_metric=training_pairs.SquaredDegreeDistance(1e-8)
        )
        pairs = list(selector.select(records))
        assert len(pairs) == 1
        assert {pairs[0][0].pano_id, pairs[0][1].pano_id} == {"near1", "near2"}

    def test_make_pair_selector_dispatches_modes(self):
        metric = training_pairs.SquaredDegreeDistance(1.0)
        all_within = training_pairs.make_pair_selector("all_within_distance", metric)
        same_seq = training_pairs.make_pair_selector("same_sequence", metric)
        same_seq_dist = training_pairs.make_pair_selector("same_sequence_and_distance", metric)
        assert isinstance(all_within, training_pairs.AllPairsWithinDistance)
        assert isinstance(same_seq, training_pairs.SameSequencePairSelector)
        assert same_seq.distance_metric is None
        assert isinstance(same_seq_dist, training_pairs.SameSequencePairSelector)
        assert same_seq_dist.distance_metric is metric

    def test_make_pair_selector_rejects_unknown_mode(self):
        metric = training_pairs.SquaredDegreeDistance(1.0)
        with pytest.raises(ValueError, match="Unknown pair_selector_mode"):
            training_pairs.make_pair_selector("bogus", metric)

    def test_load_training_pairs_config_reads_dedicated_file(self, tmp_path):
        config_path = tmp_path / "training_pairs.yaml"
        config_path.write_text(
            "pair_selector_mode: same_sequence\nprefix_int: src\n",
            encoding="utf-8",
        )
        config = training_pairs.load_training_pairs_config(
            config_file=config_path,
            project_cfg={"pair_selector_mode": "all_within_distance", "distance_threshold": 0.25},
        )
        assert config["pair_selector_mode"] == "same_sequence"
        assert config["distance_threshold"] == 0.25
        assert config["prefix_int"] == "src"
        assert config["prefix_out"] == "out"

    def test_load_records_round_trips_search_point_id(self, tmp_path):
        metadata_path = tmp_path / "info.csv"
        metadata_path.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id\n"
            "a,1.0,2.0,90.0,0.0,0.0,2023-04,,anchor\n"
            "legacy,3.0,4.0,90.0,0.0,0.0,2020-01,,\n",
            encoding="utf-8",
        )
        by_id = {record.pano_id: record for record in training_pairs.load_records(metadata_path)}
        assert by_id["a"].search_point_id == "anchor"
        assert by_id["legacy"].search_point_id == training_pairs.LEGACY_SEARCH_POINT_ID

    def test_load_records_parses_step_index(self, tmp_path):
        metadata_path = tmp_path / "info.csv"
        metadata_path.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id,step_index\n"
            "anchor,1.0,2.0,90.0,0.0,0.0,2023-04,,seqA,0\n"
            "fwd2,1.0001,2.0,90.0,0.0,0.0,2023-04,,seqA,2\n"
            "bwd1,0.9999,2.0,90.0,0.0,0.0,2023-04,,seqA,-1\n"
            "legacy,3.0,4.0,90.0,0.0,0.0,2020-01,,,\n",
            encoding="utf-8",
        )
        by_id = {record.pano_id: record for record in training_pairs.load_records(metadata_path)}
        assert by_id["anchor"].step_index == 0
        assert by_id["fwd2"].step_index == 2
        assert by_id["bwd1"].step_index == -1
        assert by_id["legacy"].step_index is None

    def test_build_training_pairs_honors_pair_selector_mode_config(self, tmp_path, monkeypatch):
        source_dir = tmp_path / "images" / "pano"
        input_dir = tmp_path / "temp" / "train_A"
        output_dir = tmp_path / "temp" / "train_B"
        label_dir = tmp_path / "temp" / "train_cond"
        source_dir.mkdir(parents=True)
        for name in ("a1", "a2", "b1"):
            Image.new("L", (1024, 512), 120).save(source_dir / f"{name}.png")
        metadata_path = source_dir / "info.csv"
        manifest_path = source_dir / "sequence_manifest.csv"
        metadata_path.write_text(
            "pano_id,lat,lon,heading,pitch,roll,date,search_point,search_point_id\n"
            "a1,1.0,2.0,90.0,0.0,0.0,2023-04,,seqA\n"
            "a2,1.0,2.0,90.0,0.0,0.0,2023-04,,seqA\n"
            "b1,1.0,2.0,90.0,0.0,0.0,2020-01,,unknown\n",
            encoding="utf-8",
        )
        manifest_path.write_text(
            "sequence_id,planned_count,downloaded_count,status,verified_at,updated_at\n"
            "seqA,3,3,ready,2026-01-01,2026-01-01\n",
            encoding="utf-8",
        )
        monkeypatch.setitem(training_pairs._cfg, "pair_selector_mode", "same_sequence")
        monkeypatch.setattr(training_pairs, "SEQUENCE_MANIFEST_PATH", manifest_path)
        writer = training_pairs.CopyBidirectionalSampleWriter(
            source_dir=source_dir,
            input_dir=input_dir,
            output_dir=output_dir,
            label_dir=label_dir,
            prefix_int="int",
            prefix_out="out",
            prefix_ins="ins",
        )
        count = training_pairs.build_training_pairs(metadata_path, sample_writer=writer)
        assert count == 2
        assert sorted(path.name for path in input_dir.iterdir()) == ["int00000.png", "int00001.png"]


    def test_training_rejects_unselected_blurred_member(self, tmp_path, monkeypatch):
        from argparse import Namespace
        from panocrawler.tools.pipelines import run_training_pipeline

        monkeypatch.delenv("PANOCRAWLER_IMAGES_ROOT", raising=False)
        root = tmp_path / "images"
        source = root / "pano"
        source.mkdir(parents=True)
        rows = ["pano_id,lat,lon,search_point_id"]
        for group in ("bad", "good"):
            for index in range(3):
                pid = f"{group}{index}"
                rows.append(f"{pid},1,2,{group}")
                im = Image.new("L", (1024, 512), 120)
                if pid == "bad2":
                    for x in range(0, 1024, 2):
                        im.paste(200, (x, 0, x+1, 352))
                im.save(source / f"{pid}.png")
        (root / "info.csv").write_text("\n".join(rows))
        subset = root / "subset.csv"
        subset.write_text("\n".join(r for r in rows if not r.startswith(("bad2", "good2"))))
        manifest = root / "sequence_manifest.csv"
        manifest.write_text("sequence_id,status,downloaded_count\nbad,ready,3\ngood,ready,3\n")
        output = tmp_path / "pairs"
        count = training_pairs.build_training_pairs(subset, source_dir=source,
            sequence_manifest_path=manifest, output_dir=output)
        assert count == 2
        assert (source / "bad2.png").is_file()

        config = {"images_root": str(root), "temp_dir": str(output),
                  "training_pairs_config_file": str(tmp_path / "unused.yaml")}
        args = Namespace(input=str(subset))
        assert run_training_pipeline(args, config).success
        assert len(list((output / "train_A").glob("*.png"))) == 2
        (source / "good2.png").unlink()
        assert not run_training_pipeline(args, config).success
        assert len(list((output / "train_A").glob("*.png"))) == 2
