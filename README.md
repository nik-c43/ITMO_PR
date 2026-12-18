# KUKA youBot в MuJoCo и ROS 2 Jazzy

Одна рука, два пальца, неподвижная база. Эталонный сценарий поднимает красный кубик
с ребром 18 мм на 50 мм и ставит на синюю площадку. Для него достаточно CPU.
OpenPI, подготовка наблюдений и преобразование действий остаются в `brain_vla_pi`.

| Запястье | Внешний ракурс |
|---|---|
| ![Кубик в кадре запястья](docs/youbot-wrist.png) | ![Сцена с неподвижной базой](docs/youbot-exterior.png) |

## Запуск

В корне репозитория на Linux с Docker выполните

```bash
docker/run.sh
```

Команда собирает образ, загружает [фиксированные версии платформы](docker/platform.lock)
и запускает `ros2 launch sortbot_ros youbot.launch.py` без окна. Первый запуск требует сети.
По умолчанию работает камера запястья. Для двух ракурсов и отдельного пространства имён
вместо команды выше используйте

```bash
docker/run.sh ros2 launch sortbot_ros youbot.launch.py profile:=dual namespace:=lab
```

Второй терминал в том же контейнере открывается через `docker exec -it youbot /entrypoint.sh bash`.
Для VLA используйте тот же DDS-домен и сеть, например контейнер с
`--network container:youbot --ipc container:youbot` и тем же `ROS_DOMAIN_ID`.
При запуске в образе VLA достаточно общего workspace с тремя пакетами платформы,
пакетом `ros/sortbot_ros` и корнем этого репозитория в `PYTHONPATH`.

## Проверки

Каждая команда ниже запускает собственный контейнер. Остановите предыдущий через Ctrl+C.

```bash
docker/run.sh docker/check.sh dual
docker/run.sh docker/check.sh wrist
docker/run.sh docker/check.sh mock
docker/run.sh python3 -m pytest -q -p no:cacheprovider tests ros/sortbot_ros/test
```

Первые две команды запускают свежую сцену в namespace `test`, проверяют TF, часы,
состояние и кадры, отправляют цели обоим контроллерам, проверяют feedback, отмену и результат.
Затем клиент выполняет перенос через actions. Высота подъёма и конечная позиция
проверяются по `sim/cube`. Вариант `mock` поднимает `youbot_bringup` с
`robot:=youbot use_mock:=true rviz:=false` и проверяет удержание и отмену без камер и физики.
Запускайте проверки только в изолированном контейнере, без подключения к роботу.

## Контракт для VLA

Имена приведены при пустом namespace. При `namespace:=lab` добавляется префикс
`/lab` к топикам данных и actions. Часы, TF и имена кадров остаются общими.
Потребителям времени симулятора нужен `use_sim_time:=true`.

| Интерфейс | Тип | Данные |
|---|---|---|
| `/joint_states` | `sensor_msgs/msg/JointState` | 100 Гц, позиции и скорости. Читать по именам, колёса и ролики неподвижны |
| `/arm_controller/follow_joint_trajectory` | `control_msgs/action/FollowJointTrajectory` | `arm_joint_1`…`arm_joint_5`, рад. Третий сустав от −5,18363 до 0 |
| `/gripper_controller/follow_joint_trajectory` | тот же action | `gripper_finger_joint_l`, `gripper_finger_joint_r`, от 0 до 0,0115 м каждый. Рост раскрывает захват |
| `/wrist/image_raw`, `/wrist/camera_info` | `sensor_msgs/msg/Image`, `CameraInfo` | RGB8 320×180, `wrist_optical` |
| `/exterior/image_raw`, `/exterior/camera_info` | те же типы | Только `dual`, RGB8 320×240, `exterior_optical` |
| `/tf`, `/tf_static` | `tf2_msgs/msg/TFMessage` | Дерево от `base_footprint` через `base_link`, `arm_link_5`, `gripper_palm_link` до `tcp` и камер |
| `/clock` | `rosgraph_msgs/msg/Clock` | Модельное время, 100 Гц |
| `/sim/cube` | `geometry_msgs/msg/PointStamped` | Только тесты симуляции, метры в `base_footprint` |

Оба профиля публикуют RGB и CameraInfo с общей меткой состояния, по умолчанию 5 Гц,
QoS reliable, volatile, глубина 2. Крепления, оптические кадры и топики камер предварительные.
Мост принимает полный набор позиций контроллера и возрастающие положительные
`time_from_start`. До новой цели дождитесь результата или отмены предыдущей.

[Модель, настройки камер, ограничения actions и проверка на роботе](docs/YOUBOT.md) ·
[Архивный прототип TidyBot](docs/TIDYBOT.md) · [Лицензия модели TidyBot](models/stanford_tidybot/LICENSE)
