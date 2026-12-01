from __future__ import annotations
import re
from pathlib import Path
from typing import cast
from collections.abc import Iterable, Mapping, Sequence

from PIL import Image, ImageDraw

from lx_dtypes.models.contracts.text_detection import (
    OcrTextBoxCore,
    PixelBoundingBoxCore,
)
from lx_anonymizer._native import native
from lx_anonymizer.region_processing.box_operations import Box, OcrResult
from lx_anonymizer.setup.custom_logger import get_logger
from lx_anonymizer.ocr.ocr import tesseract_full_image_ocr
from lx_anonymizer.image_processing.pdf_operations import convert_pdf_to_images
from lx_anonymizer.ner.spacy_extractor import (
    ExaminerDataExtractor,
    PatientDataExtractor,
    PatientInfo,
)

"""
Sensitive Region Cropper - Implementierung für das Cropping von Regionen mit sensitivem Text.

Dieses Modul erkennt sensitive Textregionen in PDFs und erstellt gecropte Versionen
der entsprechenden Bereiche für die Anonymisierung.
"""


logger = get_logger(__name__)


class _PdfPage:
    rect: _PdfRect

    def draw_rect(
        self,
        rect: object,
        color: Sequence[float] | None = None,
        fill: Sequence[float] | None = None,
    ) -> object: ...


class _PdfDocument:
    def __getitem__(self, index: int) -> _PdfPage: ...

    def save(self, filename: str) -> None: ...

    def close(self) -> None: ...


class _PdfRect:
    width: float
    height: float


class SensitiveRegionCropper:
    """
    Klasse für das Erkennen und Cropping von sensitiven Textregionen in medizinischen Dokumenten.
    """

    def __init__(
        self,
        margin: int = 20,
        min_region_size: tuple[int, int] = (100, 30),
        merge_distance: int = 50,
    ):
        """
        Initialisiert den SensitiveRegionCropper.

        Args:
            margin: Zusätzlicher Rand um sensitive Bereiche in Pixeln
            min_region_size: Minimale Größe für Crop-Regionen (Breite, Höhe)
            merge_distance: Maximaler Abstand zum Zusammenführen benachbarter Regionen
        """
        self.margin = margin
        self.min_region_size = min_region_size
        self.merge_distance = merge_distance

        # Initialisiere Extraktoren für sensitive Daten
        self.patient_extractor = PatientDataExtractor()
        self.examiner_extractor = ExaminerDataExtractor()

        self.patient_info: PatientInfo | None = None

        # Definiere sensitive Datentypen und ihre Regex-Patterns
        self.sensitive_patterns = {
            "first_name": r"[A-ZÄÖÜ][a-zäöüß]+\s*,\s*[A-ZÄÖÜ][a-zäöüß]+",
            "last_name": r"[A-ZÄÖÜ][a-zäöüß]+\s*,\s*[A-ZÄÖÜ][a-zäöüß]+",
            "birth_date": r"\b\d{1,2}\.\d{1,2}\.\d{4}\b",
            "casenumber": r"(?:Fallnummer|Fallnr|Fall\.Nr)[:\s]*(\d+)",
            "social_security": r"\b\d{2}\s?\d{2}\s?\d{2}\s?\d{4}\b",
            "phone_number": r"\b(?:\+49\s?)?(?:\d{3,5}[\s\-]?)?\d{6,8}\b",
            "address": r"[A-ZÄÖÜ][a-zäöüß\s]+(str\.|straße|platz|weg|gasse)\s*\d+",
            "examiner_first_name": r"(?:Dr\.\s?(?:med\.\s?)?)?[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-ZÄÖÜ][a-zäöüß]+)?",
            "examiner_last_name": r"(?:Dr\.\s?(?:med\.\s?)?)?[A-ZÄÖÜ][a-zäöüß]+(?:\s+[A-ZÄÖÜ][a-zäöüß]+)?",
        }

    # Füge in der Klasse SensitiveRegionCropper hinzu:

    def _enclosing_box(self, boxes: Iterable[Box]) -> Box:
        return native.region_enclosing_box(list(boxes))

    def _create_bounding_boxes_recursive(
        self,
        boxes: list[Box],
        axis: str = "x",
        gap_threshold: int | None = None,
        depth: int = 0,
        max_depth: int = 10,
    ) -> list[Box]:
        return native.region_split_recursive(
            boxes, axis, gap_threshold, self.merge_distance, depth, max_depth
        )

    def detect_sensitive_regions(
        self,
        image: Image.Image,
        word_boxes: Sequence[OcrResult],
    ) -> list[Box]:
        """
        Erkennt sensitive Textregionen basierend auf OCR-Ergebnissen und Regex-Patterns.

        Args:
            image: PIL Image Objekt
            word_boxes: Liste von (word, (x, y, width, height)) Tupeln aus OCR

        Returns:
            Liste von (x1, y1, x2, y2) Bounding Boxes für sensitive Regionen
        """
        validated_word_boxes: list[OcrResult] = [
            OcrTextBoxCore(
                text=word,
                box=PixelBoundingBoxCore(x1=box[0], y1=box[1], x2=box[2], y2=box[3]),
            ).to_ocr_result()
            for word, box in word_boxes
        ]
        sensitive_regions: list[Box] = []
        full_text = " ".join([word for word, _ in validated_word_boxes])

        logger.info(
            "sensitive_region_analysis_started words=%d", len(validated_word_boxes)
        )

        # 1. Verwende SpaCy-Extraktoren für strukturierte Erkennung
        patient_info = self.patient_extractor(full_text)

        # 2. Finde Positionen von sensitiven Daten in den Word-Boxes
        for pattern in self.sensitive_patterns.values():
            matches = re.finditer(pattern, full_text, re.IGNORECASE)

            for match in matches:
                start_pos = match.start()
                end_pos = match.end()
                matched_text = match.group()

                logger.debug("sensitive_region_pattern_matched")

                # Finde entsprechende Word-Boxes für diesen Text
                region_boxes = self._find_word_boxes_for_text_span(
                    matched_text, validated_word_boxes, start_pos, end_pos
                )

                if region_boxes:
                    # Erstelle Bounding Boxes für diese Region
                    bboxes = self._create_bounding_boxes_recursive(
                        region_boxes, axis="x"
                    )
                    sensitive_regions.extend(bboxes)  # extend statt append!

        # 3. Zusätzliche Erkennung für Patientendaten aus SpaCy-Extraktor
        if patient_info:
            sensitive_regions.extend(
                self._find_patient_data_regions(
                    patient_info, validated_word_boxes, full_text
                )
            )

        # 4. Führe benachbarte Regionen zusammen
        logger.debug(f"Sensitive regions vor Merge: {len(sensitive_regions)} Regionen")

        valid_regions: list[Box] = list(sensitive_regions)

        # merged_regions = self._merge_nearby_regions(valid_regions)
        merged_regions = valid_regions  # Deaktiviere Merging für präzisere Crops

        # 5. Erweitere Regionen um Margin und validiere Größe
        final_regions: list[Box] = []
        for x1, y1, x2, y2 in merged_regions:
            x1 = max(0, x1 - self.margin)
            y1 = max(0, y1 - self.margin)
            x2 = min(image.width, x2 + self.margin)
            y2 = min(image.height, y2 + self.margin)

            # Überprüfe minimale Größe
            if (
                x2 - x1 >= self.min_region_size[0]
                and y2 - y1 >= self.min_region_size[1]
            ):
                final_regions.append((x1, y1, x2, y2))

        logger.info(f"Gefunden {len(final_regions)} sensitive Regionen zum Cropping")
        return final_regions

    def _find_word_boxes_for_text_span(
        self,
        target_text: str,
        word_boxes: Sequence[OcrResult],
        start_pos: int = 0,
        end_pos: int = 0,
    ) -> list[Box]:
        return native.region_word_span(target_text, word_boxes)

    def _find_patient_data_regions(
        self,
        patient_info: PatientInfo | Mapping[str, str | None],
        word_boxes: Sequence[OcrResult],
        full_text: str,
    ) -> list[Box]:
        """
        Findet Regionen basierend auf extrahierten Patientendaten.
        """
        regions: list[Box] = []

        if patient_info.get("first_name") and patient_info.get("last_name"):
            full_name = f"{patient_info['first_name']} {patient_info['last_name']}"
            name_boxes = self._find_word_boxes_for_text_span(full_name, word_boxes)
            if name_boxes:
                # ALT:
                # regions.append(self._create_bounding_box(name_boxes))
                regions.extend(
                    self._create_bounding_boxes_recursive(name_boxes, axis="x")
                )

        # Geburtsdatum
        if patient_info.get("dob"):
            dob_str = str(patient_info["dob"])
            dob_boxes = self._find_word_boxes_for_text_span(dob_str, word_boxes)
            if dob_boxes:
                regions.extend(
                    self._create_bounding_boxes_recursive(dob_boxes, axis="x")
                )

        # Fallnummer
        if patient_info.get("casenumber"):
            case_str = str(patient_info["casenumber"])
            case_boxes = self._find_word_boxes_for_text_span(case_str, word_boxes)
            if case_boxes:
                regions.extend(
                    self._create_bounding_boxes_recursive(case_boxes, axis="x")
                )

        return regions

    def _create_bounding_box(self, boxes: Sequence[Box]) -> Box:
        return native.region_bounding_box_xywh(boxes)

    def _merge_nearby_regions(self, regions: Sequence[Box]) -> list[Box]:
        return native.region_merge_nearby(regions, self.merge_distance)

    def _regions_should_merge(self, region1: Box, region2: Box) -> bool:
        return native.region_should_merge(region1, region2, self.merge_distance)

    def crop_sensitive_regions(
        self, pdf_path: str, output_dir: str, page_numbers: Sequence[int] = ()
    ) -> dict[str, list[str]]:
        """
        Croppt sensitive Regionen aus einem PDF und speichert sie als separate Bilder.

        Args:
            pdf_path: Pfad zum PDF
            output_dir: Ausgabeverzeichnis für gecropte Bilder
            page_numbers: Spezifische Seitenzahlen zu verarbeiten (None = alle Seiten)

        Returns:
            Dictionary mit Seite -> Liste von Crop-Bild-Pfaden
        """
        results: dict[str, list[str]] = {}
        page_num = 0
        try:
            output_dir_path = Path(output_dir)
            output_dir_path.mkdir(parents=True, exist_ok=True)

            # Konvertiere PDF zu Bildern
            logger.info("sensitive_region_pdf_render_started")
            images = convert_pdf_to_images(pdf_path)

            selected_page_numbers = (
                list(range(len(images))) if not page_numbers else list(page_numbers)
            )
            pdf_name = Path(pdf_path).stem

            for page_num in selected_page_numbers:
                if page_num >= len(images):
                    logger.warning(f"Seite {page_num} existiert nicht in PDF")
                    continue

                logger.info(f"Verarbeite Seite {page_num + 1}")
                image = images[page_num]

                # Führe OCR durch, um Word-Boxes zu erhalten
                _full_text, word_boxes = tesseract_full_image_ocr(image)

                if not word_boxes:
                    logger.warning(f"Keine Textboxen auf Seite {page_num + 1} gefunden")
                    continue

                # Erkenne sensitive Regionen
                sensitive_regions = self.detect_sensitive_regions(image, word_boxes)

                if not sensitive_regions:
                    logger.info(
                        f"Keine sensitiven Regionen auf Seite {page_num + 1} gefunden"
                    )
                    results[f"page_{page_num + 1}"] = []
                    continue

                # Croppe und speichere sensitive Regionen
                page_crops: list[str] = []
                for i, (x1, y1, x2, y2) in enumerate(sensitive_regions):
                    # Croppe die Region
                    cropped_image = image.crop((x1, y1, x2, y2))

                    # Erstelle Dateinamen
                    crop_filename = f"{pdf_name}_page_{page_num + 1}_region_{i + 1}.png"
                    crop_path = str(output_dir_path / Path(crop_filename))

                    # Speichere das gecropte Bild
                    cropped_image.save(crop_path)
                    page_crops.append(str(crop_path))

                    logger.info("sensitive_region_crop_saved")

                results[f"page_{page_num + 1}"] = page_crops
        except Exception:
            logger.error("sensitive_region_crop_failed")
            results[f"page_{page_num + 1}"] = []

        return results

    def visualize_sensitive_regions(
        self,
        image: Image.Image,
        word_boxes: Sequence[OcrResult],
        output_path: str,
    ) -> None:
        """
        Visualisiert erkannte sensitive Regionen auf dem Bild für Debugging.

        Args:
            image: PIL Image
            word_boxes: OCR Word-Boxes
            output_path: Pfad für das Ausgabebild
        """
        # Kopiere das Bild für Visualisierung
        vis_image = image.copy()
        draw = ImageDraw.Draw(vis_image)

        # Erkenne sensitive Regionen
        sensitive_regions = self.detect_sensitive_regions(image, word_boxes)

        # Zeichne sensitive Regionen in Rot
        for i, (x1, y1, x2, y2) in enumerate(sensitive_regions):
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            draw.text((x1, y1 - 20), f"Region {i + 1}", fill="red")

        # Zeichne alle OCR Word-Boxes in Blau (optional)
        for _word, (x1, y1, x2, y2) in word_boxes:
            draw.rectangle([x1, y1, x2, y2], outline="blue", width=1)

        vis_image.save(output_path)
        logger.info("sensitive_region_visualization_saved")

    def create_anonymized_pdf_with_crops(
        self, pdf_path: str, crop_output_dir: str, anonymized_pdf_path: str
    ) -> None:
        """
        Erstellt eine anonymisierte Version des PDFs, bei der sensitive Regionen
        durch schwarze Rechtecke überdeckt werden.

        Args:
            pdf_path: Ursprüngliches PDF
            crop_output_dir: Verzeichnis mit den Crop-Daten
            anonymized_pdf_path: Pfad für das anonymisierte PDF
        """
        try:
            import pymupdf  # type: ignore[import-untyped]  # PyMuPDF

            logger.info("sensitive_region_pdf_started")

            # Öffne das ursprüngliche PDF
            doc = cast(_PdfDocument, pymupdf.open(pdf_path))

            # Konvertiere PDF zu Bildern für die Analyse
            images = convert_pdf_to_images(pdf_path)

            # Verarbeite jede Seite
            for page_num, image in enumerate(images):
                page = doc[page_num]

                # Führe OCR durch, um sensitive Bereiche zu finden
                _full_text, word_boxes = tesseract_full_image_ocr(image)

                # Erkenne sensitive Regionen
                sensitive_regions = self.detect_sensitive_regions(image, word_boxes)

                if sensitive_regions:
                    logger.info(
                        f"Anonymisiere {len(sensitive_regions)} Bereiche auf Seite {page_num + 1}"
                    )

                    # Konvertiere Pixel-Koordinaten zu PDF-Koordinaten
                    # PDF-Koordinaten haben Ursprung unten links, Bilder oben links
                    page_rect = page.rect
                    page_height = page_rect.height
                    page_width = page_rect.width

                    img_width, img_height = image.size

                    # Skalierungsfaktoren
                    scale_x = page_width / img_width
                    scale_y = page_height / img_height

                    for x1, y1, x2, y2 in sensitive_regions:
                        # Konvertiere Bildkoordinaten zu PDF-Koordinaten
                        pdf_x1 = x1 * scale_x
                        pdf_y1 = page_height - (y2 * scale_y)  # Y-Achse umkehren
                        pdf_x2 = x2 * scale_x
                        pdf_y2 = page_height - (y1 * scale_y)  # Y-Achse umkehren

                        # Erstelle schwarzes Rechteck
                        rect = pymupdf.Rect(pdf_x1, pdf_y1, pdf_x2, pdf_y2)

                        # Füge schwarzes Rechteck hinzu
                        page.draw_rect(rect, color=(0, 0, 0), fill=(0, 0, 0))

                        logger.debug("sensitive_region_redaction_applied")

            # Speichere das anonymisierte PDF
            doc.save(anonymized_pdf_path)
            doc.close()

            logger.info("sensitive_region_pdf_saved")

        except ImportError:
            logger.error("PymuPDF not installed.")
            raise
        except Exception:
            logger.error("sensitive_region_pdf_failed")
            raise


def crop_sensitive_regions_from_pdf(
    pdf_path: str, output_dir: str, margin: int = 20, visualize: bool = False
) -> dict[str, list[str]]:
    """
    Convenience-Funktion zum Cropping sensitiver Regionen aus einem PDF.

    Args:
        pdf_path: Pfad zum PDF
        output_dir: Ausgabeverzeichnis
        margin: Zusätzlicher Rand um sensitive Bereiche
        visualize: Ob Visualisierungen erstellt werden sollen

    Returns:
        Dictionary mit gecropten Bildpfaden pro Seite
    """
    cropper = SensitiveRegionCropper(margin=margin)

    results = cropper.crop_sensitive_regions(pdf_path, output_dir)

    if visualize:
        # Erstelle Visualisierungen für Debugging
        vis_dir = Path(output_dir) / "visualizations"
        vis_dir.mkdir(exist_ok=True)

        images = convert_pdf_to_images(pdf_path)
        pdf_name = Path(pdf_path).stem

        for page_num, image in enumerate(images):
            _full_text, word_boxes = tesseract_full_image_ocr(image)
            vis_path = vis_dir / f"{pdf_name}_page_{page_num + 1}_visualization.png"
            cropper.visualize_sensitive_regions(image, word_boxes, str(vis_path))

    return results
