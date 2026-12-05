import QtQuick
import QtQuick.Controls
import QtQuick.Dialogs
import QtQuick.Layouts

ApplicationWindow {
    id: root
    width: 1120
    height: 780
    minimumWidth: 820
    minimumHeight: 620
    visible: true
    title: "Lily — Local Document Assistant"
    color: "#f6f7f8"

    property real responseStartedAt: 0
    property int elapsedSeconds: 0

    function formatDuration(seconds) {
        const minutes = Math.floor(seconds / 60)
        const remainder = seconds % 60
        return minutes.toString().padStart(2, "0") + ":" + remainder.toString().padStart(2, "0")
    }

    function sendQuestion() {
        const text = questionInput.text.trim()
        if (!text || backend.isBusy)
            return
        backend.ask(text)
        questionInput.clear()
    }

    Connections {
        target: backend
        function onBusyChanged() {
            if (backend.isBusy) {
                root.responseStartedAt = Date.now()
                root.elapsedSeconds = 0
                responseTimer.start()
            } else {
                responseTimer.stop()
            }
        }
        function onModelsChanged() {
            if (modelSelector.currentIndex < 0 && backend.installedModels.length > 0)
                modelSelector.currentIndex = 0
        }
    }

    Timer {
        id: responseTimer
        interval: 250
        repeat: true
        onTriggered: root.elapsedSeconds = Math.floor((Date.now() - root.responseStartedAt) / 1000)
    }

    FileDialog {
        id: documentsDialog
        title: "Add documents to Lily"
        fileMode: FileDialog.OpenFiles
        nameFilters: ["Documents (*.pdf *.md *.txt)", "All files (*)"]
        onAccepted: backend.addDocuments(selectedFiles)
    }

    FolderDialog {
        id: projectFolderDialog
        title: "Choose where to create the project"
        onAccepted: backend.setProjectParent(selectedFolder.toString())
    }

    header: Rectangle {
        color: "#ffffff"
        height: 66
        border.color: "#e5e7eb"
        border.width: 1

        RowLayout {
            anchors.fill: parent
            anchors.leftMargin: 24
            anchors.rightMargin: 22
            spacing: 14

            Label {
                text: "Lily"
                color: "#18202a"
                font.pixelSize: 21
                font.weight: Font.DemiBold
            }

            Rectangle {
                width: 1
                height: 24
                color: "#e5e7eb"
            }

            Label {
                visible: backend.projectName.length > 0
                text: backend.projectName
                color: "#69717d"
                font.pixelSize: 13
                elide: Text.ElideRight
                Layout.maximumWidth: 300
            }

            Item { Layout.fillWidth: true }

            ComboBox {
                id: buildSelector
                visible: backend.screen === "chat"
                Layout.preferredWidth: 120
                model: backend.availableBuilds
                textRole: "name"
                currentIndex: {
                    for (let i = 0; i < backend.availableBuilds.length; ++i) {
                        if (backend.availableBuilds[i].id === backend.activeBuildId)
                            return i
                    }
                    return 0
                }
                onActivated: index => {
                    if (index >= 0)
                        backend.setBuild(backend.availableBuilds[index].id)
                }
            }

            ComboBox {
                id: modelSelector
                visible: backend.screen === "chat"
                Layout.preferredWidth: 280
                model: backend.installedModels
                textRole: "name"
                currentIndex: {
                    for (let i = 0; i < backend.installedModels.length; ++i) {
                        if (backend.installedModels[i].id === backend.activeModelId)
                            return i
                    }
                    return backend.installedModels.length > 0 ? 0 : -1
                }
                onActivated: index => {
                    if (index >= 0)
                        backend.setModel(backend.installedModels[index].id)
                }
            }

            Button {
                visible: backend.screen === "chat"
                text: "Models"
                onClicked: backend.manageModels()
            }

            Button {
                visible: backend.screen === "chat"
                text: "New project"
                onClicked: backend.openNewProject()
            }
        }
    }

    StackLayout {
        anchors.fill: parent
        currentIndex: backend.screen === "chat" ? 0 : backend.screen === "project" ? 1 : 2

        // Conversation
        Item {
            ColumnLayout {
                anchors.fill: parent
                spacing: 0

                RowLayout {
                    Layout.fillWidth: true
                    Layout.leftMargin: 26
                    Layout.rightMargin: 26
                    Layout.topMargin: 10
                    Layout.bottomMargin: 4
                    spacing: 8

                    Label {
                        text: backend.passageCount + " passages indexed"
                        color: "#78818d"
                        font.pixelSize: 12
                    }

                    Item { Layout.fillWidth: true }

                    Label {
                        visible: backend.contextCapacity > 0
                        text: "Context " + backend.contextUsed.toLocaleString() + " / " + backend.contextCapacity.toLocaleString()
                        color: "#78818d"
                        font.pixelSize: 12
                    }
                }

                ListView {
                    id: conversationList
                    Layout.fillWidth: true
                    Layout.fillHeight: true
                    clip: true
                    spacing: 10
                    model: backend.messages
                    boundsBehavior: Flickable.StopAtBounds
                    ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

                    onCountChanged: Qt.callLater(function() { conversationList.positionViewAtEnd() })
                    onContentHeightChanged: Qt.callLater(function() { conversationList.positionViewAtEnd() })

                    delegate: Item {
                        id: messageRow
                        required property var modelData
                        required property int index
                        property bool fromUser: modelData.role === "user"
                        width: conversationList.width
                        height: messageContent.implicitHeight + 18

                        RowLayout {
                            id: messageContent
                            anchors.left: parent.left
                            anchors.right: parent.right
                            anchors.leftMargin: 30
                            anchors.rightMargin: 30
                            anchors.verticalCenter: parent.verticalCenter
                            spacing: 0

                            Item { Layout.fillWidth: !messageRow.fromUser }

                            Rectangle {
                                Layout.maximumWidth: Math.min(760, conversationList.width - 100)
                                Layout.preferredWidth: Math.min(760, conversationList.width - 100)
                                implicitHeight: messageColumn.implicitHeight + (messageRow.fromUser ? 24 : 12)
                                radius: messageRow.fromUser ? 18 : 0
                                color: messageRow.fromUser ? "#e9edf2" : "transparent"

                                ColumnLayout {
                                    id: messageColumn
                                    anchors.left: parent.left
                                    anchors.right: parent.right
                                    anchors.top: parent.top
                                    anchors.margins: messageRow.fromUser ? 14 : 2
                                    spacing: 6

                                    Label {
                                        text: messageRow.fromUser ? "You" : "Lily"
                                        color: messageRow.fromUser ? "#77818d" : "#2563eb"
                                        font.pixelSize: 12
                                        font.weight: Font.DemiBold
                                    }

                                    Text {
                                        Layout.fillWidth: true
                                        text: messageRow.modelData.text
                                        color: "#202833"
                                        font.pixelSize: 15
                                        wrapMode: Text.Wrap
                                        textFormat: Text.PlainText
                                    }

                                    RowLayout {
                                        visible: !messageRow.fromUser &&
                                                 messageRow.index === backend.messages.length - 1 &&
                                                 backend.isBusy
                                        spacing: 8

                                        BusyIndicator {
                                            running: visible
                                            implicitWidth: 20
                                            implicitHeight: 20
                                        }

                                        Label {
                                            text: backend.status
                                            color: "#687383"
                                            font.pixelSize: 12
                                        }

                                        Label {
                                            text: root.formatDuration(root.elapsedSeconds)
                                            color: "#8a929e"
                                            font.pixelSize: 12
                                            font.family: "Consolas"
                                        }
                                    }

                                    ColumnLayout {
                                        visible: !messageRow.fromUser && messageRow.modelData.sources && messageRow.modelData.sources.length > 0
                                        Layout.fillWidth: true
                                        spacing: 6

                                        ToolButton {
                                            id: sourceToggle
                                            text: (checked ? "▾" : "▸") + "  Sources (" + messageRow.modelData.sources.length + ")"
                                            checkable: true
                                            checked: false
                                            font.pixelSize: 12
                                        }

                                        ColumnLayout {
                                            visible: sourceToggle.checked
                                            Layout.fillWidth: true
                                            spacing: 5

                                            Repeater {
                                                model: messageRow.modelData.sources || []
                                                delegate: Rectangle {
                                                    required property var modelData
                                                    Layout.fillWidth: true
                                                    implicitHeight: sourceContent.implicitHeight + 18
                                                    radius: 10
                                                    color: "#f0f3f7"

                                                    ColumnLayout {
                                                        id: sourceContent
                                                        anchors.fill: parent
                                                        anchors.margins: 10
                                                        spacing: 4

                                                        Button {
                                                            text: modelData.name + "  ·  " + Number(modelData.score).toFixed(2)
                                                            flat: true
                                                            leftPadding: 0
                                                            font.pixelSize: 12
                                                            onClicked: backend.openSource(modelData.path)
                                                        }

                                                        Text {
                                                            Layout.fillWidth: true
                                                            text: modelData.snippet
                                                            color: "#697482"
                                                            font.pixelSize: 12
                                                            wrapMode: Text.Wrap
                                                            maximumLineCount: 3
                                                            elide: Text.ElideRight
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }

                            Item { Layout.fillWidth: messageRow.fromUser }
                        }
                    }

                    Label {
                        anchors.centerIn: parent
                        visible: backend.messages.length === 0
                        text: "What would you like to know?\nAsk about the documents in this project."
                        color: "#77818d"
                        font.pixelSize: 18
                        horizontalAlignment: Text.AlignHCenter
                    }
                }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.leftMargin: 24
                    Layout.rightMargin: 24
                    Layout.bottomMargin: 12
                    Layout.topMargin: 8
                    implicitHeight: Math.max(74, questionInput.implicitHeight + 24)
                    radius: 16
                    color: "#ffffff"
                    border.color: questionInput.activeFocus ? "#9bbcf5" : "#dfe3e8"
                    border.width: 1

                    RowLayout {
                        anchors.fill: parent
                        anchors.margins: 12
                        spacing: 12

                        TextArea {
                            id: questionInput
                            Layout.fillWidth: true
                            Layout.fillHeight: true
                            implicitHeight: 48
                            placeholderText: "Message Lily…"
                            wrapMode: TextArea.Wrap
                            selectByMouse: true
                            font.pixelSize: 15
                            color: "#202833"
                            background: null
                            enabled: !backend.isBusy
                            Keys.onPressed: event => {
                                if (event.key === Qt.Key_Return && (event.modifiers & Qt.ControlModifier)) {
                                    root.sendQuestion()
                                    event.accepted = true
                                }
                            }
                        }

                        Button {
                            text: backend.isBusy ? "Working…" : "Send"
                            enabled: !backend.isBusy && questionInput.text.trim().length > 0
                            highlighted: true
                            onClicked: root.sendQuestion()
                        }
                    }
                }

                Label {
                    Layout.alignment: Qt.AlignHCenter
                    Layout.bottomMargin: 8
                    text: backend.status
                    color: "#88919d"
                    font.pixelSize: 11
                    visible: backend.status.length > 0 && !backend.isBusy
                }
            }
        }

        // Project creation
        Item {
            ColumnLayout {
                anchors.centerIn: parent
                width: Math.min(720, parent.width - 48)
                spacing: 18

                Label {
                    text: "Start a project"
                    color: "#1d2733"
                    font.pixelSize: 28
                    font.weight: Font.DemiBold
                }
                Label {
                    text: "Choose a folder for your project and add the documents Lily should search."
                    color: "#727d89"
                    font.pixelSize: 14
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                Label { text: "Project name"; color: "#515c68"; font.pixelSize: 12 }
                TextField {
                    id: projectNameInput
                    Layout.fillWidth: true
                    text: backend.projectFolderName
                    placeholderText: "My Project"
                    onEditingFinished: backend.setProjectName(text)
                }

                Label { text: "Save in"; color: "#515c68"; font.pixelSize: 12 }
                RowLayout {
                    Layout.fillWidth: true
                    TextField {
                        id: projectParentInput
                        Layout.fillWidth: true
                        text: backend.projectParent
                        onEditingFinished: backend.setProjectParent(text)
                    }
                    Button { text: "Browse…"; onClicked: projectFolderDialog.open() }
                }

                RowLayout {
                    Layout.fillWidth: true
                    Label { text: "Documents"; color: "#515c68"; font.pixelSize: 12 }
                    Item { Layout.fillWidth: true }
                    Button { text: "Add documents"; onClicked: documentsDialog.open() }
                }

                Rectangle {
                    Layout.fillWidth: true
                    Layout.preferredHeight: 190
                    radius: 12
                    color: "#ffffff"
                    border.color: "#e0e4e9"

                    ListView {
                        anchors.fill: parent
                        anchors.margins: 6
                        clip: true
                        model: backend.selectedFiles
                        delegate: RowLayout {
                            required property int index
                            required property var modelData
                            width: ListView.view.width
                            height: 38
                            Label {
                                Layout.fillWidth: true
                                text: String(modelData).split(/[\\/]/).pop()
                                elide: Text.ElideMiddle
                                color: "#35404d"
                            }
                            ToolButton { text: "Remove"; onClicked: backend.removeDocument(index) }
                        }
                        Label {
                            anchors.centerIn: parent
                            visible: backend.selectedFiles.length === 0
                            text: "No documents selected"
                            color: "#9aa2ad"
                        }
                    }
                }

                ProgressBar {
                    Layout.fillWidth: true
                    from: 0
                    to: 100
                    value: backend.progress
                    visible: backend.isBusy
                }
                Label {
                    text: backend.status
                    color: "#697482"
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                RowLayout {
                    Layout.fillWidth: true
                    Button { text: "Manage models"; onClicked: backend.manageModels() }
                    Item { Layout.fillWidth: true }
                    Button {
                        text: backend.isBusy ? "Building index…" : "Build search index"
                        highlighted: true
                        enabled: !backend.isBusy
                        onClicked: {
                            backend.setProjectName(projectNameInput.text)
                            backend.setProjectParent(projectParentInput.text)
                            backend.startIndexing()
                        }
                    }
                }
            }
        }

        // Model setup and management
        Item {
            id: modelsPage
            property var selectedModelIds: []
            Component.onCompleted: {
                let chosen = []
                for (let i = 0; i < backend.availableModels.length; ++i) {
                    const item = backend.availableModels[i]
                    if (item.installed)
                        chosen.push(item.id)
                }
                if (chosen.length === 0)
                    chosen.push("qwen-1.5b")
                selectedModelIds = chosen
            }

            ColumnLayout {
                anchors.centerIn: parent
                width: Math.min(760, parent.width - 48)
                spacing: 16

                Label {
                    text: "Choose your language models"
                    color: "#1d2733"
                    font.pixelSize: 28
                    font.weight: Font.DemiBold
                }
                Label {
                    text: "The document search model is downloaded once. Select the response models you want to keep on this computer."
                    color: "#727d89"
                    font.pixelSize: 14
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                Repeater {
                    model: backend.availableModels
                    delegate: Rectangle {
                        required property var modelData
                        Layout.fillWidth: true
                        implicitHeight: 82
                        radius: 12
                        color: "#ffffff"
                        border.color: "#e0e4e9"

                        RowLayout {
                            anchors.fill: parent
                            anchors.margins: 14
                            spacing: 12

                            CheckBox {
                                checked: modelsPage.selectedModelIds.indexOf(modelData.id) >= 0
                                onToggled: {
                                    let selected = modelsPage.selectedModelIds.slice()
                                    const itemIndex = selected.indexOf(modelData.id)
                                    if (checked && itemIndex < 0)
                                        selected.push(modelData.id)
                                    else if (!checked && itemIndex >= 0)
                                        selected.splice(itemIndex, 1)
                                    modelsPage.selectedModelIds = selected
                                }
                            }
                            ColumnLayout {
                                Layout.fillWidth: true
                                spacing: 3
                                Label {
                                    text: modelData.name + (modelData.installed ? "  ·  ready" : "")
                                    color: "#28323e"
                                    font.pixelSize: 14
                                    font.weight: Font.DemiBold
                                }
                                Label {
                                    text: "~" + Math.round(modelData.download / 1000000) + " MB  ·  " + modelData.ram + " RAM  ·  " + modelData.context.toLocaleString() + " token context"
                                    color: "#808a96"
                                    font.pixelSize: 12
                                }
                            }
                        }
                    }
                }

                ProgressBar {
                    Layout.fillWidth: true
                    from: 0
                    to: 100
                    value: backend.progress
                    visible: backend.isBusy
                }
                Label {
                    text: backend.status
                    color: "#697482"
                    wrapMode: Text.Wrap
                    Layout.fillWidth: true
                }

                RowLayout {
                    Layout.fillWidth: true
                    Item { Layout.fillWidth: true }
                    Button {
                        text: backend.isBusy ? "Preparing models…" : "Download selected models"
                        highlighted: true
                        enabled: !backend.isBusy
                        onClicked: modelsPage.selectedModelIds.length > 0
                                   ? backend.downloadModels(modelsPage.selectedModelIds)
                                   : backend.downloadModels([])
                    }
                }
            }
        }
    }
}
