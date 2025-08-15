# -*- coding: utf-8 -*-
from flask import Flask, render_template, request, jsonify
import json

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/test')
def test():
    return jsonify({'status': 'OK', 'message': 'Сервер работает!'})

if __name__ == '__main__':
    print("Запускаем простой сервер...")
    app.run(debug=True, host='0.0.0.0', port=5000)


