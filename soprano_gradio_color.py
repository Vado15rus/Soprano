import gradio as gr
from soprano_demo_gpu_trace_verbose import soprano_process

def process_audio(file_path):
    """
    file_path — это строка с путем к mp3 файлу
    """
    data, compression = soprano_process(file_path)

    # Формируем HTML для красивого отображения
    html_output = "<div style='font-family: monospace;'>"
    for d in data:
        if d["type"] == "operator_template":
            html_output += f"<div style='color:blue;'><b>ОПЕРАТОР:</b> {d['value']}</div>"
        elif d["type"] == "client_keywords":
            html_output += f"<div style='color:green;'><b>КЛИЕНТ (ключевые слова):</b> {', '.join(d['value'])}</div>"
        elif d["type"] == "client_repeat":
            html_output += f"<div style='color:orange;'><b>КЛИЕНТ (повтор):</b> {d['value']}</div>"
        else:
            html_output += f"<div><b>КЛИЕНТ:</b> {d['value']}</div>"

    html_output += f"<div style='margin-top:10px; font-weight:bold;'>💰 Экономия ASR: {compression*100:.1f}%</div>"
    html_output += "</div>"
    return html_output

# ======================
# Gradio интерфейс
# ======================
iface = gr.Interface(
    fn=process_audio,
    inputs=gr.Audio(type="filepath", label="Загрузите mp3 звонка"),
    outputs=gr.HTML(label="Результат Sopranо"),
    title="Sopranо – речевая аналитика",
    description="Загружайте mp3 звонок и сразу видьте обработанные шаблоны, ключевые слова и экономию ASR"
)

# ======================
# Запуск локального сервера
# ======================
if __name__ == "__main__":
    # server_name="127.0.0.1" — принудительно IPv4
    # share=False — без внешнего доступа, локально
    iface.launch(server_name="127.0.0.1", server_port=7860, share=False)
