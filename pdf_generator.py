import os
import io
import json
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether
from reportlab.pdfgen import canvas

def generate_pdf_report(analysis_row, username, image_path=None, annotated_path=None):
    """
    Generates a professional, multi-metric PDF Skin Analysis Report.
    Returns bytes in a BytesIO buffer.
    """
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=36,
        leftMargin=36,
        topMargin=36,
        bottomMargin=36
    )

    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#1E293B')
    )
    
    subtitle_style = ParagraphStyle(
        'DocSub',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#64748B')
    )
    
    heading2_style = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#0F172A'),
        spaceBefore=10,
        spaceAfter=6
    )
    
    body_style = ParagraphStyle(
        'BodyDark',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#334155')
    )
    
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontName='Helvetica-Oblique',
        fontSize=8,
        leading=11,
        textColor=colors.HexColor('#64748B')
    )

    story = []

    # Header Banner
    story.append(Paragraph("AI-BASED FACE RECOGNITION &amp; SKIN ANALYSIS SYSTEM", title_style))
    story.append(Paragraph(f"Comprehensive Visual Skin Evaluation Report &bull; Reference #{analysis_row['id']}", subtitle_style))
    story.append(Spacer(1, 12))

    # Meta Info Table
    date_str = analysis_row['created_at'].replace('T', ' ')
    meta_data = [
        [
            Paragraph(f"<b>Patient / User:</b> {username}", body_style),
            Paragraph(f"<b>Date &amp; Time:</b> {date_str}", body_style),
            Paragraph(f"<b>Overall Skin Score:</b> <font color='#2563EB'><b>{analysis_row['overall_score']}/100</b></font>", body_style)
        ]
    ]
    t_meta = Table(meta_data, colWidths=[180, 200, 140])
    t_meta.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#F8FAFC')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
    ]))
    story.append(t_meta)
    story.append(Spacer(1, 14))

    # Primary Concern Card
    primary_concern = analysis_row['primary_concern']
    concern_text = f"<b>Primary Identified Concern:</b> <font color='#DC2626'>{primary_concern}</font>"
    story.append(Paragraph(concern_text, heading2_style))

    # Metrics Table
    metrics_data = [
        ["Skin Parameter", "Measurement / Count", "Severity / Rating", "Reference Standard"],
        ["Acne & Blemishes", f"{analysis_row['acne_count']} spots detected", analysis_row['acne_severity'], "Optimal: 0-2 spots"],
        ["Hyperpigmentation", f"{analysis_row['dark_spot_count']} localized spots", analysis_row['pigmentation_severity'], "Optimal: Low/None"],
        ["Wrinkles & Creases", f"{analysis_row['wrinkle_count']} lines ({analysis_row['wrinkle_density']}%)", analysis_row['wrinkle_severity'], "Optimal: Minimal"],
        ["Redness (Erythema)", f"{analysis_row['redness_percent']}% cheek area", analysis_row['redness_severity'], "Normal: < 8.0%"],
        ["Texture & Pores", f"{analysis_row['texture_score']} roughness index", analysis_row['texture_quality'], "Optimal: Smooth (< 40)"]
    ]

    t_metrics = Table(metrics_data, colWidths=[150, 130, 120, 120])
    t_metrics.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1E293B')),
        ('TEXTCOLOR', (0,0), (-1,0), colors.white),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,0), 9),
        ('BOTTOMPADDING', (0,0), (-1,0), 6),
        ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
        ('FONTNAME', (0,1), (-1,-1), 'Helvetica'),
        ('FONTSIZE', (0,1), (-1,-1), 8.5),
        ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ('TOPPADDING', (0,1), (-1,-1), 5),
        ('BOTTOMPADDING', (0,1), (-1,-1), 5),
    ]))
    story.append(t_metrics)
    story.append(Spacer(1, 14))

    # AI Smart Diagnostic Strategy & Grade Banner
    try:
        recs = json.loads(analysis_row['recommendations_json'])
    except Exception:
        recs = {}

    score = analysis_row['overall_score']
    tier = recs.get("tier", "optimal" if score >= 82 else ("severe" if score < 55 else ("good" if score >= 70 else "moderate")))
    grade = recs.get("grade", "A+ (Excellent)" if score >= 82 else ("D/F (Critical)" if score < 55 else ("A- (Good)" if score >= 70 else "B/C (Moderate)")))
    strat_title = recs.get("strategy_title", "Preventative Longevity & Environmental Defense" if score >= 82 else ("Emergency Barrier Reconstruction" if score < 55 else "Targeted Condition Correction"))
    summary_text = recs.get("summary", "Personalized skincare protocol generated via facial computer-vision feature analysis.")

    # Strategy Banner colors
    if tier == "optimal":
        banner_bg = colors.HexColor('#ECFDF5')
        banner_border = colors.HexColor('#059669')
        banner_title_col = '#065F46'
    elif tier == "severe":
        banner_bg = colors.HexColor('#FFF1F2')
        banner_border = colors.HexColor('#E11D48')
        banner_title_col = '#9F1239'
    elif tier == "good":
        banner_bg = colors.HexColor('#F0F9FF')
        banner_border = colors.HexColor('#0284C7')
        banner_title_col = '#075985'
    else:
        banner_bg = colors.HexColor('#FFFBEB')
        banner_border = colors.HexColor('#D97706')
        banner_title_col = '#92400E'

    banner_p = Paragraph(
        f"<font size='10' color='{banner_title_col}'><b>AI PROTOCOL: {strat_title.upper()}</b></font><br/>"
        f"<b>Diagnostic Classification:</b> Grade {grade} &bull; <b>Skin Health Index:</b> {score}/100<br/>"
        f"<font size='8' color='#334155'>{summary_text}</font>",
        body_style
    )
    t_strat = Table([[banner_p]], colWidths=[520])
    t_strat.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), banner_bg),
        ('BOX', (0,0), (-1,-1), 1.5, banner_border),
        ('TOPPADDING', (0,0), (-1,-1), 8),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('LEFTPADDING', (0,0), (-1,-1), 10),
        ('RIGHTPADDING', (0,0), (-1,-1), 10),
    ]))
    story.append(t_strat)
    story.append(Spacer(1, 12))

    # Daily Skincare Regimen (AM / PM)
    story.append(Paragraph("Prescribed Daily Skincare Protocol (AM / PM)", heading2_style))
    am_items = "<br/>".join([f"&bull; {x}" for x in recs.get("morning", ["Cleanse with low-pH cleanser", "Hydrate with hyaluronic serum", "Broad-Spectrum SPF 50+"])])
    pm_items = "<br/>".join([f"&bull; {x}" for x in recs.get("evening", ["Cleanse to remove daily debris", "Targeted treatment active", "Nourishing barrier moisturizer"])])

    recs_table_data = [
        [
            Paragraph("<b>Morning Protocol (AM) &mdash; Defense &amp; UV Shield</b>", body_style),
            Paragraph("<b>Evening Protocol (PM) &mdash; Cellular Reset &amp; Repair</b>", body_style)
        ],
        [
            Paragraph(am_items, body_style),
            Paragraph(pm_items, body_style)
        ]
    ]
    t_recs = Table(recs_table_data, colWidths=[260, 260])
    t_recs.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#F1F5F9')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_recs)
    story.append(Spacer(1, 10))

    # Ingredients: What to Apply vs What to Avoid
    key_ings = "<br/>".join([f"&check; {x}" for x in recs.get("key_ingredients", ["Ceramides", "Niacinamide", "SPF 50", "Hyaluronic Acid"])])
    avoid_ings = "<br/>".join([f"&times; {x}" for x in recs.get("ingredients_to_avoid", ["Harsh abrasive scrubs", "Drying alcohol astringents", "Unbuffered acids"])])

    ing_table_data = [
        [
            Paragraph("<font color='#065F46'><b>Target Actives (Recommended to Apply)</b></font>", body_style),
            Paragraph("<font color='#9F1239'><b>Contraindicated (Harmful Ingredients to Avoid)</b></font>", body_style)
        ],
        [
            Paragraph(key_ings, body_style),
            Paragraph(avoid_ings, body_style)
        ]
    ]
    t_ing = Table(ing_table_data, colWidths=[260, 260])
    t_ing.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (0,-1), colors.HexColor('#F0FDF4')),
        ('BACKGROUND', (1,0), (1,-1), colors.HexColor('#FFF1F2')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('INNERGRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('VALIGN', (0,0), (-1,-1), 'TOP'),
    ]))
    story.append(t_ing)
    story.append(Spacer(1, 10))

    # 3-Phase Recovery Roadmap
    if recs.get("recovery_timeline"):
        story.append(Paragraph("Predicted Recovery &amp; Progress Roadmap", heading2_style))
        timeline_rows = [["Milestone Window", "Phase Focus", "Physiological Target"]]
        for p in recs.get("recovery_timeline", []):
            timeline_rows.append([
                Paragraph(f"<b>{p.get('phase', '')}</b>", body_style),
                Paragraph(f"<b>{p.get('title', '')}</b>", body_style),
                Paragraph(p.get('action', ''), body_style)
            ])
        t_time = Table(timeline_rows, colWidths=[90, 130, 300])
        t_time.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#1E293B')),
            ('TEXTCOLOR', (0,0), (-1,0), colors.white),
            ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
            ('FONTSIZE', (0,0), (-1,0), 8.5),
            ('BOTTOMPADDING', (0,0), (-1,0), 5),
            ('GRID', (0,0), (-1,-1), 0.5, colors.HexColor('#CBD5E1')),
            ('ROWBACKGROUNDS', (0,1), (-1,-1), [colors.white, colors.HexColor('#F8FAFC')]),
            ('TOPPADDING', (0,1), (-1,-1), 5),
            ('BOTTOMPADDING', (0,1), (-1,-1), 5),
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
        ]))
        story.append(t_time)
        story.append(Spacer(1, 10))

    # Clinical Guidance Box
    if recs.get("clinical_guidance"):
        clin_text = f"<b>Clinical &amp; Dermatological Advisory:</b> {recs.get('clinical_guidance')}"
        clin_box = Table([[Paragraph(clin_text, body_style)]], colWidths=[520])
        clin_box.setStyle(TableStyle([
            ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#EFF6FF')),
            ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#93C5FD')),
            ('TOPPADDING', (0,0), (-1,-1), 6),
            ('BOTTOMPADDING', (0,0), (-1,-1), 6),
            ('LEFTPADDING', (0,0), (-1,-1), 8),
            ('RIGHTPADDING', (0,0), (-1,-1), 8),
        ]))
        story.append(clin_box)
        story.append(Spacer(1, 10))

    # Legal / Non-Medical Disclaimer Box
    disclaimer_box = [
        [
            Paragraph(
                "<b>Notice &amp; Non-Medical Disclaimer:</b> This visual skin assessment is an educational computer-vision "
                "demonstration for beauty-tech tracking only. It does NOT constitute medical, dermatological, or clinical diagnosis. "
                "Lighting, camera optics, resolution, and makeup can influence image-based indicators. Consult a board-certified "
                "dermatologist for medical skin concerns.",
                disclaimer_style
            )
        ]
    ]
    t_disc = Table(disclaimer_box, colWidths=[520])
    t_disc.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,-1), colors.HexColor('#FEF2F2')),
        ('BOX', (0,0), (-1,-1), 0.5, colors.HexColor('#FCA5A5')),
        ('TOPPADDING', (0,0), (-1,-1), 6),
        ('BOTTOMPADDING', (0,0), (-1,-1), 6),
        ('LEFTPADDING', (0,0), (-1,-1), 8),
        ('RIGHTPADDING', (0,0), (-1,-1), 8),
    ]))
    story.append(t_disc)

    doc.build(story)
    buffer.seek(0)
    return buffer
