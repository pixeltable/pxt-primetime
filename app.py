import pixeltable as pxt
import pixeltable.functions as pxtf

TableModel = pxt.model_base()

clip_fn = pxtf.huggingface.clip.using(model_id='openai/clip-vit-base-patch32')
sentence_fn = pxtf.huggingface.sentence_transformer.using(
    model_id='sentence-transformers/all-MiniLM-L6-v2'
)

PROMPT = (
    'You are creating a miniature diorama scene. '
    'Movie: "{title}". '
    'Plot: {promo_text}. '
    'This frame shows a key moment where: {transcript_text}. '
    'Create a detailed prompt for an image generator following this structure: '
    'An intricate miniature diorama of [describe the scene], '
    'photographed with a tilt-shift lens creating selective focus and a dreamlike toy-world atmosphere. '
    'Describe the shot type, lighting (emphasize dramatic miniature lighting), '
    'tiny handcrafted details, materials (felt, clay, wood), color palette, and mood. '
    'The scene should feel both cinematic and charmingly handmade. '
    'Write only the prompt, no preamble or explanation. '
    'Do not include text, typography, or words in the image.'
)


class ClassVids(TableModel, name='class_vids'):
    video: pxt.Video
    title: pxt.String
    promo_img: pxt.Image
    promo_text: pxt.String
    duration = pxtf.video.get_duration(video)
    scenes = video.scene_detect_histogram(fps=10, threshold=0.6, min_scene_len=100)


class ClassFrames(
    TableModel,
    name='class_frames',
    base=ClassVids,
    iterator=pxtf.video.frame_iterator(ClassVids.video, num_frames=10),
):
    __indexes__ = [
        pxt.EmbeddingIndex(frame, embedding=clip_fn, name='frame_clip')  # type: ignore[name-defined]
    ]


class ClassScenes(
    TableModel,
    name='class_scenes',
    base=ClassVids,
    iterator=pxtf.video.video_splitter(
        video=ClassVids.video,
        segment_times=ClassVids.scenes[1:].start_time,
        mode='fast',
    ),
):
    audio = pxtf.video.extract_audio(video_segment)
    transcription = pxtf.whisper.transcribe(audio, model='base')
    transcript_text = transcription.text.astype(pxt.String)
    beginning_frame = video_segment.extract_frame(timestamp=0)
    prompt_text = pxtf.string.format(
        PROMPT,
        title=ClassVids.title,
        promo_text=ClassVids.promo_text,
        transcript_text=transcript_text,
    )
    prompt_response = pxtf.gemini.generate_content(
        contents=[prompt_text, beginning_frame],
        model='gemini-3.8-flash',
    )
    scene_prompt = prompt_response['candidates'][0]['content']['parts'][0]['text']
    # The insert passes on_error='ignore' so one failed image doesn't stop the row.
    image_response = pxtf.gemini.generate_content(
        contents=scene_prompt,
        model='gemini-3.1-flash-image',
        config={'response_modalities': ['IMAGE'], 'image_config': {'aspect_ratio': '16:9'}},
    )
    scene_image = (
        image_response['candidates'][0]['content']['parts'][0]['inline_data']['data']
    ).astype(pxt.Image | None)


class ClassSentences(
    TableModel,
    name='class_sentences',
    base=ClassScenes,
    iterator=pxtf.string.string_splitter(
        ClassScenes.transcript_text, separators='sentence'
    ),
):
    __indexes__ = [
        pxt.EmbeddingIndex(text, embedding=sentence_fn, name='sentences_embed')  # type: ignore[name-defined]
    ]


# Defining ClassSentences resolves ClassScenes while that class is still unbound, and Pixeltable
# rewrites the scene iterator in place. Rebuild it so schema update binds scene times to class_vids.
ClassScenes.__table_spec__['iterator'] = pxtf.video.video_splitter(
    video=ClassVids.video,
    segment_times=ClassVids.scenes[1:].start_time,
    mode='fast',
)
